"""Integration test for the optional Streamlit UI using an isolated account database."""

from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from src import config, memory
from src.store import db


def test_workspace_actions(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_DIR", tmp_path / "db")
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path / "memory")
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=45
    ).run()

    def widget(elements, label):
        return next(e for e in elements if e.label == label)

    def click(label):
        widget(app.button, label).click().run()
        assert not app.exception

    user = app.session_state["account"][0]

    def count():
        with closing(db.connect(user)) as conn:
            return conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]

    assert count() == 0

    click("Preview statement")
    assert count() == 0

    click("Confirm statement import")
    imported = count()
    assert imported > 0

    click("Preview statement")
    click("Confirm statement import")
    assert count() == imported

    widget(app.radio, "Entry type").set_value("Refund")
    widget(app.text_input, "Description").set_value("UI test refund")
    widget(app.number_input, "Amount (USD)").set_value(7.25)
    click("Confirm transaction")
    with closing(db.connect(user)) as conn:
        assert (
            conn.execute(
                "SELECT amount_cents FROM transactions WHERE description=?", ("UI test refund",)
            ).fetchone()[0]
            == -725
        )

    widget(app.text_input, "Goal name").set_value("Travel").run()
    click("Confirm new goal")
    widget(app.number_input, "Contribution (USD)").set_value(25.0)
    click("Confirm contribution")
    with closing(db.connect(user)) as conn:
        from src.finance.savings import goal_progress

        assert goal_progress(conn, "Travel")["saved"] == 25

    widget(app.checkbox, "Use saved preferences").check().run()
    widget(app.text_input, "New preference").set_value("Show totals first")
    click("Save preference")
    assert "Show totals first" in memory.load(user)

    widget(app.checkbox, "Enable packaged skills").check().run()
    assert not app.exception

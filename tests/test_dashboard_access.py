import pytest

from src.demo_access import ReadOnlyMCP


def test_empty_account(tmp_path):
    from contextlib import closing

    from src.demo_access import budget_rows
    from src.finance import reports
    from src.store import db

    with closing(db.connect(1971, tmp_path)) as conn:
        assert budget_rows(conn, "2019-10") == []
        assert reports.summary(conn, "2019-10-01", "2019-10-31")["total"]["net"] == 0


def test_allowlist():
    class Client:
        def tools_for_chat_template(self):
            return [{"function": {"name": n}} for n in ("get_summary", "set_budget")]

        def call(self, name, args):
            assert name == "get_summary"
            return {"ok": True}

    gate = ReadOnlyMCP(Client())
    assert len(gate.tools_for_chat_template()) == 1
    assert gate.call("get_summary", {})["ok"]

    for name in ("set_budget", "remember", "add_transaction", "unknown"):
        assert "error" in gate.call(name, {})


def test_budget_review(tmp_path):
    from contextlib import closing
    from datetime import date

    import pytest

    from src.demo_access import budget_defaults, budget_request, save_reviewed, split_limits
    from src.finance.budget import get_budget
    from src.store import db

    text = "Set a monthly budget of $1,000 for October 2019"
    assert budget_request(text) and not budget_request("What is my current budget?")
    assert budget_defaults(text, date.today()) == (date(2019, 10, 1), 1000)

    limits = split_limits(1000, ["dining", "groceries", "shopping"])
    with closing(db.connect(4, tmp_path)) as conn:
        old = get_budget(conn, "2019-10")

        with pytest.raises(ValueError):
            save_reviewed(conn, "2019-10", 999, limits, old)

        assert get_budget(conn, "2019-10") == old
        assert save_reviewed(conn, "2019-10", 1000, limits, old)["total"] == 1000

        with pytest.raises(ValueError):
            save_reviewed(conn, "2019-10", 1000, limits, old)

    with closing(db.connect(4, tmp_path)) as conn:
        assert get_budget(conn, "2019-10")["limits"] == limits

    with closing(db.connect(5, tmp_path)) as conn:
        assert not get_budget(conn, "2019-10")["limits"]


@pytest.fixture
def spending_client(tmp_path, monkeypatch):
    from contextlib import closing

    from src.ingestion.pipeline import add_transaction
    from src.mcp_client import FinanceMCP
    from src.store import db

    monkeypatch.setenv("FINANCE_KB_PRELOAD", "0")
    with closing(db.connect(1971, tmp_path)) as conn:
        assert add_transaction(conn, "2019-09-10", 50, "dining")["ok"]
        assert add_transaction(conn, "2019-10-10", 90, "dining")["ok"]

    with FinanceMCP(1971, tmp_path) as client:
        yield client


def test_dashboard_spending_tools_are_read_only(spending_client, tmp_path):
    from contextlib import closing

    from src.store import db

    gate = ReadOnlyMCP(spending_client)
    visible = {t["function"]["name"] for t in gate.tools_for_chat_template()}
    assert {"get_spending_insights", "forecast_spending", "simulate_spending"} <= visible
    assert {"get_summary", "compare_months"} <= visible

    with closing(db.connect(1971, tmp_path)) as conn:
        before = list(conn.iterdump())
        insights = gate.call("get_spending_insights", {"month_a": "2019-09", "month_b": "2019-10"})
        assert insights["largest_increase"] == {"categories": ["dining"], "difference": 40}

        forecast = gate.call("forecast_spending", {"history_months": 2, "months_ahead": 3})
        assert (forecast["monthly_forecast"], forecast["total_forecast"]) == (70, 210)

        simulation = gate.call(
            "simulate_spending",
            {
                "month": "2019-09",
                "category": "dining",
                "reduction_pct": 20,
                "months": 6,
            },
        )
        assert (simulation["monthly_savings"], simulation["total_savings"]) == (10, 60)
        assert list(conn.iterdump()) == before


@pytest.mark.parametrize(
    "name",
    [
        "ingest_file",
        "add_transaction",
        "set_budget",
        "set_strategy_budget",
        "create_savings_goal",
        "add_savings_contribution",
    ],
)
def test_dashboard_hides_and_blocks_write_tools(name):
    from unittest.mock import Mock

    client = Mock()
    client.tools_for_chat_template.return_value = [{"function": {"name": name}}]
    gate = ReadOnlyMCP(client)
    assert gate.tools_for_chat_template() == []
    assert "error" in gate.call(name, {})
    client.call.assert_not_called()


@pytest.mark.parametrize(
    "question",
    [
        "How much would I save in my budget over six months if I cut monthly dining spending by 20%?",
        "What if I change my monthly budget by cutting grocery spending by 10%?",
        "Simulate a change in my dining budget for October 2019.",
        "Run a simulation of a new grocery budget with a 10% cut.",
        "How would my budget change if I spent less on dining?",
        "I already set my budget. How much is left?",
        "After the budget update, what is remaining?",
        "WHAT-IF: how much could we save in our budget?",
    ],
)
def test_dashboard_keeps_simulations_in_chat(question):
    from src.demo_access import budget_request

    assert not budget_request(question)


@pytest.mark.parametrize(
    "request_text",
    [
        "Prepare a monthly budget for November 2019.",
        "Update my October 2019 budget to $900.",
        "Save my new dining budget.",
    ],
)
def test_dashboard_still_routes_budget_edits_to_review(request_text):
    from src.demo_access import budget_request

    assert budget_request(request_text)


def test_dashboard_simulation_then_budget_review(tmp_path, monkeypatch, spending_client):
    pytest.importorskip("streamlit")
    from contextlib import closing
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from src import agent, config, demo_model, memory
    from src.finance.budget import get_budget
    from src.store import db
    from tests.test_agent import ScriptedLLM, call

    monkeypatch.setattr(config, "DB_DIR", tmp_path)
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path / "memory")
    answer = "You would save 60 USD over six months."
    model = ScriptedLLM(
        [
            call("simulate_spending", month="2019-09", category="dining", reduction_pct=20, months=6),
            answer,
        ]
    )
    monkeypatch.setattr(demo_model, "get_model", lambda model_id: model)

    def open_test_user(user, ingest=True):
        assert user == 1971 and not ingest
        return spending_client

    monkeypatch.setattr(agent, "open_user", open_test_user)

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=45
    ).run()
    assert not app.exception
    next(w for w in app.selectbox if w.label == "Sample account").select(1971).run()
    assert not app.exception

    question = (
        "How much would I save in my budget over six months if I cut monthly dining "
        "spending by 20% compared with September 2019?"
    )
    app.chat_input[0].set_value(question).run()
    assert not app.exception and not app.error
    assert "budget_review" not in app.session_state
    assert app.session_state["history"][-1] == ("assistant", answer)
    assert model.seen[-1][-1]["name"] == "simulate_spending"

    app.chat_input[0].set_value("Set my budget for 2019-13 to $900.").run()
    assert not app.exception and "budget_review" not in app.session_state
    assert "valid month" in app.session_state["history"][-1][1]

    app.chat_input[0].set_value("Set my October 2019 budget to $900.").run()
    assert not app.exception and not app.error
    assert app.session_state["budget_review"]["amount"] == 900
    assert len(model.seen) == 2
    with closing(db.connect(1971, tmp_path)) as conn:
        assert not get_budget(conn, "2019-10")["limits"]


def test_clear_chat_after_first_reply(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from pathlib import Path
    from unittest.mock import Mock

    from streamlit.testing.v1 import AppTest

    from src import agent, config, demo_model
    from tests.test_agent import ScriptedLLM

    monkeypatch.setattr(config, "DB_DIR", tmp_path)
    client = Mock()
    client.tools_for_chat_template.return_value = []
    client.call.return_value = {}
    monkeypatch.setattr(agent, "open_user", lambda user, ingest: client)
    model = ScriptedLLM(["I can help with your budget.", "I can help with your savings."])
    monkeypatch.setattr(demo_model, "get_model", lambda model_id: model)

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=20
    ).run()
    assert not app.exception
    assert not any(b.label == "Clear chat" for b in app.button)
    assert any("What would you like to explore?" in m.value for m in app.markdown)
    for count, question in enumerate(["What can you do?", "And savings?"], start=1):
        app.chat_input[0].set_value(question).run()
        assert not app.exception and not app.error
        assert len(model.seen) == count
        assert len(app.chat_message) == count * 2
        assert not any("What would you like to explore?" in m.value for m in app.markdown)
        assert sum(b.label == "Clear chat" for b in app.button) == 1

    next(b for b in app.button if b.label == "Clear chat").click().run()
    assert not app.exception and not app.error
    assert app.session_state["history"] == [] and app.session_state["context"] is None
    assert not app.chat_message and not any(b.label == "Clear chat" for b in app.button)
    assert any("What would you like to explore?" in m.value for m in app.markdown)
    assert len(model.seen) == 2


@pytest.mark.parametrize("strategy", ["50/30/20", "historical", "peers"])
def test_reviewed_strategy_matches_preview(tmp_path, strategy):
    from contextlib import closing

    from src.demo_access import save_reviewed
    from src.finance import budget
    from src.ingestion.pipeline import add_transaction
    from src.store import db

    with closing(db.init_user(1971, tmp_path)) as conn:
        add_transaction(conn, "2019-09-10", 120, "dining")
        old = budget.get_budget(conn, "2019-11")
        plan = budget.partition_budget(conn, strategy)
        limits = {a["category"]: a["limit"] for a in plan["allocations"]}
        assert budget.get_budget(conn, "2019-11") == old

        saved = save_reviewed(conn, "2019-11", plan["total_budget"], limits, old, strategy)
        assert saved["strategy"] == strategy and saved["limits"] == limits


def test_stale_historical_preview_is_rejected(tmp_path):
    from contextlib import closing

    from src.demo_access import save_reviewed
    from src.finance import budget
    from src.ingestion.pipeline import add_transaction
    from src.store import db

    with closing(db.init_user(1971, tmp_path)) as conn:
        add_transaction(conn, "2019-09-10", 120, "dining")
        old = budget.get_budget(conn, "2019-11")
        plan = budget.partition_budget(conn, "historical")
        limits = {a["category"]: a["limit"] for a in plan["allocations"]}
        add_transaction(conn, "2019-09-20", 60, "groceries")

        with pytest.raises(ValueError, match="allocation changed"):
            save_reviewed(conn, "2019-11", plan["total_budget"], limits, old, "historical")
        assert budget.get_budget(conn, "2019-11") == old


def test_dashboard_memory_is_read_only(tmp_path, spending_client):
    pytest.importorskip("streamlit")
    from src.demo_workspace import DashboardAgent
    from tests.test_agent import ScriptedLLM

    agent = DashboardAgent(
        ScriptedLLM([]), ReadOnlyMCP(spending_client), 1971, use_memory=True, memory_dir=tmp_path
    )
    assert "remember" not in {tool["function"]["name"] for tool in agent.tools}
    assert not agent._execute("remember", {"note": "new"})[1]
    assert "Dashboard chat is read-only" in agent.messages[0]["content"]


def test_insights_and_strategy_preview(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from contextlib import closing
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from src import config
    from src.finance import budget
    from src.ingestion.pipeline import add_transaction
    from src.store import db

    monkeypatch.setattr(config, "DB_DIR", tmp_path)

    with closing(db.init_user(1971, tmp_path)) as conn:
        for month in ("08", "09", "10"):
            add_transaction(conn, f"2019-{month}-10", 120, "groceries")

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard.py")).run()

    def widget(items, label):
        return next(w for w in items if w.label == label)

    widget(app.selectbox, "Sample account").select(1971).run()

    for view in ("Forecast", "Peers", "What if", "Changes"):
        widget(app.segmented_control, "Analysis").set_value(view).run()
        assert not app.exception and not app.error

        if view == "What if":
            assert any("$144.00" in h.value for h in app.subheader)

    widget(app.button, "Prepare monthly budget").click().run()
    widget(app.selectbox, "Allocation").select("historical").run()
    widget(app.button, "Preview limits").click().run()

    with closing(db.connect(1971, tmp_path)) as conn:
        assert not budget.get_budget(conn, "2019-10")["limits"]

        widget(app.button, "Confirm budget").click().run()
        assert not app.exception and not app.error
        assert budget.get_budget(conn, "2019-10")["strategy"] == "historical"


def test_top_purchases_ranked_before_refunds(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from contextlib import closing
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from src import config
    from src.ingestion.pipeline import add_transaction
    from src.store import db

    monkeypatch.setattr(config, "DB_DIR", tmp_path)

    with closing(db.init_user(1971, tmp_path)) as conn:
        for i, category in enumerate(["other", "home", "dining", "shopping", "travel", "transport"]):
            assert add_transaction(conn, "2019-10-10", 100 - i, category)["ok"]

        assert add_transaction(conn, "2019-10-11", -90, "other")["ok"]

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard.py")).run()
    next(w for w in app.selectbox if w.label == "Sample account").select(1971).run()
    assert not app.exception

    bars = next(h.proto.body for h in app.get("html") if "finance-bars" in h.proto.body)
    assert bars.count("<li>") == 5
    assert bars.split("<li>")[1].startswith("<div>Other<b>$100.00")
    assert "Transport" not in bars


def test_budget_negation_and_invalid_month():
    from datetime import date

    from src.demo_access import budget_defaults, budget_request

    for text in [
        "Do not change my budget.",
        "Don't set my budget",
        "How much did I spend in the new budget?",
    ]:
        assert not budget_request(text)

    for month in ["2019-00", "2019-13"]:
        with pytest.raises(ValueError):
            budget_defaults("Set my budget for " + month, date.today())

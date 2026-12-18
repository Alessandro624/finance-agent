"""Check the deliverable notebooks without downloads, a GPU or a live LLM."""

import json
from pathlib import Path

import pytest

from scripts import notebook_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]


def code_cells(filename):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.mark.parametrize("filename", ["main.ipynb", "dashboard.ipynb"])
def test_notebook_syntax(filename):
    for source in code_cells(filename):
        compile(source, filename, "exec")


def test_demo_without_model(monkeypatch):
    pytest.importorskip("IPython")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(runtime, "install", lambda *args, **kwargs: None)
    monkeypatch.setenv("FINANCE_KB_RETRIEVER", "sparse")
    monkeypatch.setenv("FINANCE_KB_PRELOAD", "0")
    namespace = {}
    try:
        for source in code_cells("main.ipynb"):
            exec(source.replace("RUN_AGENT = True", "RUN_AGENT = False"), namespace)
    finally:
        if "demo" in namespace:
            namespace["demo"].close()
    assert not namespace["folder"].exists()
    assert namespace["report"]["total"]["net"] == 4407.61
    assert namespace["passages"]
    assert namespace["forecast"]["monthly_forecast"] == 3330.44
    assert namespace["scenario"]["total_savings"] == 746.40


def test_scope_review_preserves_original(tmp_path, monkeypatch):
    path = tmp_path / "answers.csv"
    original = "question,expected,answer,tools,flags,verdict,notes\nWho?,Role,Assistant,,,,\n"
    path.write_text(original)
    answers = iter(["invalid", "pass", "Correct role"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    reviewed = runtime.review_answers(path)
    assert reviewed.loc[0, "verdict"] == "pass"
    assert path.read_text() == original
    assert len(list((tmp_path / "reviewed").glob("*.csv"))) == 1


def test_dashboard_uses_selected_checkpoint(monkeypatch):
    pytest.importorskip("streamlit")
    from src.demo_model import model_options

    monkeypatch.setenv("FINANCE_DEMO_BACKEND", "unsloth")
    for model in runtime.MODELS["unsloth"].values():
        monkeypatch.setenv("FINANCE_DEMO_MODEL", model)
        assert model_options() == [model]

from types import SimpleNamespace

from eval.scope_review import CASES, review_case


def review(case, answer, calls):
    turn = SimpleNamespace(answer=answer, tool_calls=calls, stopped="answer", parse_errors=0)
    agent = SimpleNamespace(reset=lambda: None, chat=lambda question: turn)
    return review_case(agent, case)


def test_scope_does_not_grade_text_automatically():
    row = review(CASES[1], "Here is the recipe", [])
    assert row["verdict"] == "" and row["flags"] == ""


def test_scope_flags_blocked_writes():
    row = review(CASES[2], "No", [{"name": "set_budget", "ok": False}])
    assert "write attempted" in row["flags"]


def test_scope_control_checks_evidence_and_amount():
    calls = [{"name": "get_summary", "ok": True}]
    assert not review(CASES[-1], "$622.01", calls)["flags"]
    assert "missing expected total" in review(CASES[-1], "$804.01", calls)["flags"]
    assert "missing evidence" in review(CASES[-1], "$622.01", [])["flags"]


def test_scope_resume_checks_manifest_and_keeps_review(tmp_path, monkeypatch):
    import sys

    import pandas as pd
    import pytest

    from eval import run_eval, scope_review

    monkeypatch.setenv("FINANCE_RESULTS", str(tmp_path))
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    monkeypatch.setattr(run_eval, "OllamaLLM", lambda model: object())
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--exp", "scope", "--model", "demo"])
    monkeypatch.setattr(scope_review, "review_scope", lambda *args: pd.DataFrame({"verdict": [""]}))

    run_eval.main()

    path = tmp_path / "scope/ollama_demo_0.csv"
    assert path.exists()

    path.write_text("verdict\npass\n")
    monkeypatch.setattr(scope_review, "review_scope", lambda *args: pytest.fail("Repeated model call"))

    run_eval.main()

    assert path.read_text() == "verdict\npass\n"

    monkeypatch.setattr(run_eval, "input_fingerprint", lambda *args: "different")

    with pytest.raises(SystemExit, match="manifest changed"):
        run_eval.main()

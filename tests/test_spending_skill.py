import json
from contextlib import closing
from unittest.mock import Mock

from src import guardrails, prompts, skills
from src.agent import Agent
from src.demo_access import ReadOnlyMCP
from src.ingestion.pipeline import add_transaction
from src.mcp_client import FinanceMCP
from src.store import db
from tests.test_agent import ScriptedLLM, call

NAME = "spending-analysis"


def test_spending_skill_discovery():
    (entry,) = [s for s in skills.index() if s["name"] == NAME]
    assert set(entry) == {"name", "description"} and entry["description"]
    body = skills.load(NAME)["instructions"]
    for tool in ("get_spending_insights", "forecast_spending", "simulate_spending"):
        assert tool in body and tool in ReadOnlyMCP.allowed
    assert not any(tool in body for tool in guardrails.CONFIRM_TOOLS)


def test_spending_examples_require_indexed_skill():
    index = skills.index()
    other_skills = [s for s in index if s["name"] != NAME]
    for entries in (None, [], other_skills):
        prompt = prompts.build_system_prompt(skills_index=entries)
        assert "<spending_examples>" not in prompt
        assert NAME not in prompt

    prompt = prompts.build_system_prompt(skills_index=index)
    assert prompt.count("<spending_examples>") == 1
    examples = prompt.split("<spending_examples>")[1].split("</spending_examples>")[0]
    single, multi = examples.split("User:")[1:]
    assert "forecast_spending(" in single and "load_skill(" not in single
    calls = [line for line in multi.splitlines() if line.startswith("Assistant:")]
    assert calls[0] == 'Assistant: load_skill(name="spending-analysis")'
    assert (
        multi.index("get_spending_insights(")
        < multi.index("largest_increase")
        < multi.index("simulate_spending(")
    )
    assert skills.load(NAME)["instructions"] not in prompt


def test_spending_skill_hidden_when_disabled():
    client = Mock()
    client.tools_for_chat_template.return_value = []
    client.call.return_value = {}
    agent = Agent(None, client, 1971, use_memory=False, use_skills=False)
    assert NAME not in agent.messages[0]["content"]
    assert "load_skill" not in {t["function"]["name"] for t in agent.tools}


def test_spending_skill_read_only_workflow(tmp_path, monkeypatch):
    monkeypatch.setenv("FINANCE_KB_PRELOAD", "0")
    with closing(db.connect(1971, tmp_path)) as conn:
        for month, dining, travel in [("08", 40, 60), ("09", 50, 60), ("10", 90, 30)]:
            assert add_transaction(conn, f"2019-{month}-10", dining, "dining")["ok"]
            assert add_transaction(conn, f"2019-{month}-11", travel, "travel")["ok"]
        before = list(conn.iterdump())

        answer = "Dining rose by $40. Estimated November spending is $110. Simulated savings total $108."
        model = ScriptedLLM(
            [
                call("load_skill", name=NAME),
                call("get_spending_insights", month_a="2019-09", month_b="2019-10"),
                call("forecast_spending", history_months=3, months_ahead=1),
                call("simulate_spending", month="2019-10", category="dining", reduction_pct=20, months=6),
                answer,
            ]
        )
        with FinanceMCP(1971, tmp_path) as client:
            agent = Agent(
                model,
                ReadOnlyMCP(client),
                1971,
                use_memory=False,
                use_skills=True,
                confirm=guardrails.auto_confirm(False),
            )
            turn = agent.chat(
                "Which category rose most from September to October 2019? Forecast all "
                "November spending from the last three months. How much would I save "
                "over six months by cutting that category's October spending by 20%?"
            )
        assert list(conn.iterdump()) == before

    assert turn.stopped == "answer" and turn.answer == answer and not turn.verifier_retries
    assert all(c["ok"] for c in turn.tool_calls)
    loaded, comparison, forecast, simulation = [c["result"] for c in turn.tool_calls]
    system = model.seen[0][0]["content"]
    assert loaded == skills.load(NAME)
    assert NAME in system and loaded["instructions"] not in system
    result = model.seen[1][-1]
    assert result["name"] == "load_skill"
    assert json.dumps(loaded["instructions"], ensure_ascii=False) in result["content"]
    assert comparison["largest_increase"] == {"categories": ["dining"], "difference": 40}
    assert forecast["monthly_forecast"] == 110
    assert simulation["total_savings"] == 108

import pytest

from eval.run_eval import score
from src.agent import Agent
from src.finance.periods import PeriodError, month_bounds
from src.finance.savings import preview_goal
from src.llm import Generation


class Model:
    def complete(self, *args, **kwargs):
        return Generation("You spent $98765.43.", [], [])


class MCP:
    def tools_for_chat_template(self):
        return []

    def call(self, name, args):
        return {}


def test_fail_closed():
    t = Agent(Model(), MCP(), 4, use_memory=False, use_skills=False).chat("How much did I spend?")
    assert t.stopped == "unsupported" and "98765" not in t.answer and t.verifier_retries == 1


def test_preview():
    assert preview_goal(5000, "2020-12-31")["required_per_month"] == 357.15


def test_strict_month():
    with pytest.raises(PeriodError):
        month_bounds("2019-10-12")


def test_score_distractor():
    q = {"answer_type": "number", "expected": 500}
    assert score(q, "$500.00")
    assert not score(q, "Not $500, but $800.")


def test_empty_alerts():
    q = {"answer_type": "category_set", "expected": []}
    assert score(q, "None.") and not score(q, "I cannot answer.")

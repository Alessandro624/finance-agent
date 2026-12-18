"""Tests of the agent loop with a scripted model (no GPU): the model's replies are fixed strings in
the Gemma 4 format, so the harness logic (parsing, guardrails, verifier, loop) is tested alone."""

import pytest

from src import config, guardrails
from src.agent import Agent
from src.llm import Generation, parse_tool_calls

pytestmark = pytest.mark.skipif(
    not (config.STATEMENTS / "profiles.json").exists(), reason="run scripts/export_statements.py first"
)
S = '<|"|>'


class ScriptedLLM:
    family = "gemma"

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def complete(self, messages, tools=None, seed=0):
        self.seen.append(messages)
        raw = self.replies.pop(0)
        calls, errors = parse_tool_calls(raw, "gemma")
        return Generation(raw, calls, errors)


def call(tool, **args):
    def fmt(v):
        return f"{S}{v}{S}" if isinstance(v, str) else ("null" if v is None else str(v))

    return f"<|tool_call>call:{tool}{{" + ",".join(f"{k}:{fmt(v)}" for k, v in args.items()) + "}<tool_call|>"


@pytest.fixture(scope="module")
def mcp(tmp_path_factory):
    from src.agent import open_user

    client = open_user(1971, tmp_path_factory.mktemp("db"))
    yield client
    client.close()


def make(mcp, replies, tmp_path, **kw):
    return Agent(
        ScriptedLLM(replies), mcp, 1971, memory_dir=tmp_path, confirm=guardrails.auto_confirm(True), **kw
    )


def test_tool_then_answer(mcp, tmp_path):
    agent = make(
        mcp,
        [
            call("get_summary", start="2019-09-01", end="2019-09-30", group_by=None),
            "In September you spent $4,407.61 net.",
        ],
        tmp_path,
    )
    t = agent.chat("How much did I spend in September 2019?")
    assert t.answer == "In September you spent $4,407.61 net." and t.llm_calls == 2
    assert t.tool_calls[0]["ok"] and not t.unsupported_numbers
    tool_msg = [m for m in agent.messages if m["role"] == "tool"][0]["content"]
    assert tool_msg.startswith('<tool_output tool="get_summary"')  # untrusted wrapping


def test_verifier_catches_invented_number(mcp, tmp_path):
    agent = make(
        mcp,
        [
            call("get_summary", start="2019-09-01", end="2019-09-30", group_by=None),
            "You spent $4,500.00.",
            "You spent $4,407.61.",
        ],
        tmp_path,
    )
    t = agent.chat("How much did I spend in September 2019?")
    assert t.verifier_retries == 1 and t.answer == "You spent $4,407.61." and not t.unsupported_numbers
    assert "do not come from any tool" in agent.messages[-2]["content"]


def test_confirmation_denied(mcp, tmp_path):
    agent = Agent(
        ScriptedLLM([call("add_savings_contribution", name="car", amount=100), "Ok, nothing saved."]),
        mcp,
        1971,
        memory_dir=tmp_path,
        confirm=guardrails.auto_confirm(False),
    )
    t = agent.chat("save 100 for the car")
    assert not t.tool_calls[0]["ok"] and "did NOT confirm" in t.tool_calls[0]["result"]["error"]


def test_parse_error_feedback_and_loop(mcp, tmp_path):
    bad = f"<|tool_call>call:get_budget{{month:{S}2019-10}}<tool_call|>"
    agent = make(mcp, [bad, call("get_budget", month="2019-10"), "No budget for October."], tmp_path)
    t = agent.chat("budget?")
    assert t.parse_errors == 1 and t.tool_calls[0]["ok"]
    looping = make(mcp, [call("get_budget", month="2019-10")] * 5, tmp_path)
    assert looping.chat("budget?").stopped == "loop"


def test_memory_skill_and_context_clearing(mcp, tmp_path):
    agent = make(
        mcp,
        [
            call("remember", note="prefers answers in Italian"),
            call("load_skill", name="monthly-report"),
            call("get_budget", month="2019-09"),
            call("get_budget", month="2019-08"),
            "Fatto.",
        ],
        tmp_path,
        keep_tool_results=2,
    )
    t = agent.chat("ricordati che preferisco l'italiano e fammi il report")
    assert [c["name"] for c in t.tool_calls] == ["remember", "load_skill", "get_budget", "get_budget"]
    assert "Steps" in t.tool_calls[1]["result"]["instructions"]
    last_context = agent.llm.seen[-1]
    assert "cleared to save context" in [m for m in last_context if m["role"] == "tool"][0]["content"]
    fresh = make(mcp, [], tmp_path)
    assert "prefers answers in Italian" in fresh.messages[0]["content"]  # memory in next session
    assert "monthly-report" in fresh.messages[0]["content"]  # skills index


def test_skill_called_as_tool_is_loaded(mcp, tmp_path):
    agent = make(mcp, [call("monthly-report", month="2019-10"), "Ok."], tmp_path)
    t = agent.chat("monthly report for October 2019")
    assert t.tool_calls[0]["ok"] and "Steps" in t.tool_calls[0]["result"]["instructions"]


@pytest.mark.parametrize(
    "answer, bad",
    [
        ("A settembre hai speso 5.799,61 $, netto 4.407,61 $ (circa 4.408).", []),
        ("Hai speso 4407.61 e risparmiato 1234.50.", [1234.5]),
        ("Il 3 ottobre 2019 hai speso 12 dollari.", [12]),
    ],
)
def test_numeric_verifier(answer, bad):
    ev = ['{"spent":5799.61,"net":4407.61}']
    assert guardrails.unsupported_numbers(answer, ev) == bad


def test_currency_evidence_and_ambiguous_thousands():
    from src.guardrails import unsupported_numbers

    assert unsupported_numbers("$25 and $2000", ["2019-10-25"]) == [25, 2000]
    assert unsupported_numbers("$1.25", ["1250"]) == [1.25]
    assert unsupported_numbers("$1250", ["1.25"]) == [1250]
    assert unsupported_numbers("4.407", ["4407"]) == []

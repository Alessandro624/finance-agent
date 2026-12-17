"""End-to-end test of the MCP server through the harness client (spawns the server process)."""

import pytest

from src import config
from src.mcp_client import FinanceMCP, split_docstring
from src.store import db

pytestmark = pytest.mark.skipif(
    not (config.STATEMENTS / "profiles.json").exists(), reason="run scripts/export_statements.py first"
)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("db")
    db.init_user(1971, d).close()
    with FinanceMCP(1971, d) as c:
        c.call("ingest_file", {"filename": "user_1971.csv"})
        yield c


def test_tool_schemas(client):
    tools = {t["function"]["name"]: t["function"] for t in client.tools_for_chat_template()}
    assert len(tools) >= 3  # project requirement
    s = tools["get_summary"]["parameters"]["properties"]
    assert "anyOf" not in s["category"] and "groceries" in s["category"]["enum"]
    assert s["start"]["description"].startswith("first day")
    assert "Args" not in tools["get_summary"]["description"]


def test_calls_and_errors(client):
    total = client.call("get_summary", {"start": "2019-09-01", "end": "2019-09-30", "group_by": None})[
        "total"
    ]
    assert total["net"] == 4407.61
    assert "not authorized" in client.call("ingest_file", {"filename": "../raw/users_data.csv"})["error"]
    assert "Unknown tool" in client.call("rm_rf", {})["error"]
    assert "group_by" in client.call("get_summary", {"group_by": "year"})["error"]
    assert "YYYY-MM-DD" in client.call("get_summary", {"start": "31/12/2019"})["error"]
    assert client.call("find_transactions", {"text": "Taxi", "limit": 1})["matches"] >= 0


def test_split_docstring():
    summary, params = split_docstring("Do X.\n\n    Args:\n        a: first\n        b: second\n")
    assert summary == "Do X." and params == {"a": "first", "b": "second"}


def test_spending_tool_schemas(client):
    names = {"get_spending_insights", "forecast_spending", "simulate_spending"}
    assert names <= set(client.tool_names())
    tools = {t["function"]["name"]: t["function"] for t in client.tools_for_chat_template()}
    assert names <= tools.keys()
    for name in names:
        tool = tools[name]
        assert tool["description"] and "Args:" not in tool["description"]
        assert all(p.get("description") for p in tool["parameters"]["properties"].values())

    insights = tools["get_spending_insights"]["parameters"]
    assert set(insights["required"]) == {"month_a", "month_b"}
    for month in ("month_a", "month_b"):
        assert insights["properties"][month]["type"] == "string"

    forecast = tools["forecast_spending"]["parameters"]
    assert not forecast["required"]
    simulation = tools["simulate_spending"]["parameters"]
    assert set(simulation["required"]) == {"month", "category", "reduction_pct"}
    assert simulation["properties"]["month"]["type"] == "string"

    for schema in (forecast, simulation):
        category = schema["properties"]["category"]
        assert category["type"] == "string"
        assert set(category["enum"]) == set(config.CATEGORIES)

    for schema, name, default in (
        (forecast, "history_months", 3),
        (forecast, "months_ahead", 1),
        (simulation, "months", 1),
    ):
        prop = schema["properties"][name]
        assert (prop["type"], prop["minimum"], prop["default"]) == ("integer", 1, default)

    pct = simulation["properties"]["reduction_pct"]
    assert (pct["type"], pct["minimum"], pct["maximum"]) == ("number", 0, 100)


def test_spending_insights_call(client):
    result = client.call("get_spending_insights", {"month_a": "2019-09", "month_b": "2019-10"})
    assert "error" not in result, result
    assert (result["net_a"], result["net_b"]) == (4407.61, 2792.23)
    assert (result["difference"], result["change_pct"]) == (-1615.38, -36.65)
    assert result["largest_increase"] == {"categories": ["health_personal_care"], "difference": 393.97}
    assert result["largest_decrease"] == {"categories": ["transport"], "difference": -482.32}
    assert {row["category"] for row in result["by_category"]} == set(config.CATEGORIES)


def test_forecast_spending_defaults(client):
    result = client.call("forecast_spending", {})
    assert "error" not in result, result
    assert result["history_net"] == {"2019-08": 2791.47, "2019-09": 4407.61, "2019-10": 2792.23}
    assert result["forecast_start"] == result["forecast_end"] == "2019-11"
    assert result["monthly_forecast"] == result["total_forecast"] == 3330.44


def test_forecast_spending_by_category(client):
    result = client.call(
        "forecast_spending",
        {
            "category": "groceries",
            "history_months": 2,
            "months_ahead": 3,
        },
    )
    assert "error" not in result, result
    assert result["history_net"] == {"2019-09": 622.01, "2019-10": 778.94}
    assert (result["forecast_start"], result["forecast_end"]) == ("2019-11", "2020-01")
    assert (result["monthly_forecast"], result["total_forecast"]) == (700.48, 2101.44)


@pytest.mark.parametrize("duration, months, total", [({}, 1, 124.40), ({"months": 6}, 6, 746.40)])
def test_simulate_spending_duration(client, duration, months, total):
    result = client.call(
        "simulate_spending",
        {
            "month": "2019-09",
            "category": "groceries",
            "reduction_pct": 20,
            **duration,
        },
    )
    assert "error" not in result, result
    assert (result["month"], result["months"]) == ("2019-09", months)
    assert (result["base_net"], result["simulated_net"]) == (622.01, 497.61)
    assert (result["difference"], result["monthly_savings"]) == (-124.40, 124.40)
    assert result["total_savings"] == total


@pytest.mark.parametrize(
    "tool, arguments, message",
    [
        ("get_spending_insights", {"month_a": "2019-09"}, "month_b"),
        ("get_spending_insights", {"month_a": "2019-09", "month_b": "2019-09"}, "different months"),
        ("get_spending_insights", {"month_a": "2019-09", "month_b": "2019-13"}, "Invalid month"),
        ("get_spending_insights", {"month_a": "2014-10", "month_b": "2019-10"}, "Insufficient data"),
        ("forecast_spending", {"history_months": 0}, "history_months"),
        ("forecast_spending", {"months_ahead": True}, "months_ahead"),
        ("forecast_spending", {"category": "invalid"}, "category"),
        (
            "simulate_spending",
            {"month": "2019-11", "category": "groceries", "reduction_pct": 20},
            "future month",
        ),
        ("simulate_spending", {"category": "groceries", "reduction_pct": 20}, "month"),
        ("simulate_spending", {"month": "2019-09", "category": "groceries"}, "reduction_pct"),
        ("simulate_spending", {"month": "2019-09", "reduction_pct": 20}, "category"),
    ],
)
def test_spending_tool_errors(client, tool, arguments, message):
    result = client.call(tool, arguments)
    assert message in result["error"]


@pytest.mark.parametrize(
    "field, value",
    [
        ("category", "invalid"),
        ("reduction_pct", -1),
        ("reduction_pct", 101),
        ("reduction_pct", "20"),
        ("months", 0),
        ("months", "6"),
    ],
)
def test_simulate_spending_invalid_arguments(client, field, value):
    arguments = {"month": "2019-09", "category": "groceries", "reduction_pct": 20}
    arguments[field] = value
    result = client.call("simulate_spending", arguments)
    assert field in result["error"]

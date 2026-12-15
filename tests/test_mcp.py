"""End-to-end test of the MCP server through the harness client (spawns the server process)."""
import pytest

from src import config
from src.mcp_client import FinanceMCP, split_docstring
from src.store import db

pytestmark = pytest.mark.skipif(not (config.STATEMENTS / "profiles.json").exists(),
                                reason="run scripts/export_statements.py first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("db")
    db.init_user(1971, d).close()
    with FinanceMCP(1971, d) as c:
        c.call("ingest_file", {"filename": "user_1971.csv"})
        yield c


def test_tool_schemas(client):
    tools = {t["function"]["name"]: t["function"] for t in client.tools_for_chat_template()}
    assert len(tools) >= 3                                            # project requirement
    s = tools["get_summary"]["parameters"]["properties"]
    assert "anyOf" not in s["category"] and "groceries" in s["category"]["enum"]
    assert s["start"]["description"].startswith("first day")
    assert "Args" not in tools["get_summary"]["description"]


def test_calls_and_errors(client):
    total = client.call("get_summary", {"start": "2019-09-01", "end": "2019-09-30", "group_by": None})["total"]
    assert total["net"] == 4407.61
    assert "not authorized" in client.call("ingest_file", {"filename": "../raw/users_data.csv"})["error"]
    assert "Unknown tool" in client.call("rm_rf", {})["error"]
    assert "group_by" in client.call("get_summary", {"group_by": "year"})["error"]
    assert "YYYY-MM-DD" in client.call("get_summary", {"start": "31/12/2019"})["error"]
    assert client.call("find_transactions", {"text": "Taxi", "limit": 1})["matches"] >= 0


def test_split_docstring():
    summary, params = split_docstring("Do X.\n\n    Args:\n        a: first\n        b: second\n")
    assert summary == "Do X." and params == {"a": "first", "b": "second"}

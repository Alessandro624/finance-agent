from contextlib import closing
from decimal import Decimal

import pytest

from src import config
from src.finance.insights import get_spending_insights
from src.finance.periods import PeriodError
from src.ingestion.pipeline import add_transaction
from src.store import db


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect("test", tmp_path)) as connection:
        yield connection


def add_rows(conn, *rows):
    for date, amount, category in rows:
        result = add_transaction(conn, date, amount, category, description=category)
        assert result["ok"], result


@pytest.fixture
def statement(conn):
    add_rows(
        conn,
        ("2019-09-01", 100, "groceries"),
        ("2019-09-04", -20, "groceries"),
        ("2019-09-12", 40, "dining"),
        ("2019-09-30 23:59:59", 20, "transport"),
        ("2019-10-01", 120, "groceries"),
        ("2019-10-08", 10, "dining"),
        ("2019-10-31", 3, "travel"),
    )
    return conn


def test_insights_net_changes_and_refunds(statement):
    result = get_spending_insights(statement, "2019-09", "2019-10")
    assert (result["month_a"], result["month_b"], result["currency"]) == ("2019-09", "2019-10", "USD")
    assert (result["net_a"], result["net_b"]) == (140, 133)
    assert (result["difference"], result["change_pct"]) == (-7, -5)
    assert result["largest_increase"] == {"categories": ["groceries"], "difference": 40}
    assert result["largest_decrease"] == {"categories": ["dining"], "difference": -30}

    rows = result["by_category"]
    assert [row["category"] for row in rows] == sorted(config.CATEGORIES)
    by_category = {row["category"]: row for row in rows}
    assert by_category["groceries"] == {
        "category": "groceries", "net_a": 80, "net_b": 120, "difference": 40, "change_pct": 50,
    }
    assert by_category["dining"]["change_pct"] == -75
    assert sum(Decimal(str(row["difference"])) for row in rows) == Decimal(str(result["difference"]))


def test_insights_missing_categories_in_populated_months(statement):
    result = get_spending_insights(statement, "2019-09", "2019-10")
    values = {
        row["category"]: (row["net_a"], row["net_b"], row["difference"], row["change_pct"])
        for row in result["by_category"]
    }
    assert values["transport"] == (20, 0, -20, -100)
    assert values["travel"] == (0, 3, 3, None)
    assert values["home"] == (0, 0, 0, None)


def test_insights_reversed_nonconsecutive_months(statement):
    add_rows(statement, ("2019-08-31", 100, "groceries"))
    result = get_spending_insights(statement, "2019-10", "2019-08")
    assert (result["net_a"], result["net_b"]) == (133, 100)
    assert (result["difference"], result["change_pct"]) == (-33, -24.81)
    assert result["largest_increase"] is None
    assert result["largest_decrease"] == {"categories": ["groceries"], "difference": -20}


def test_insights_tied_changes_in_cents(conn):
    add_rows(
        conn,
        ("2019-09-01", 0.10, "groceries"),
        ("2019-10-01", 0.30, "groceries"),
        ("2019-10-01", 0.20, "dining"),
        ("2019-09-01", 0.30, "transport"),
        ("2019-10-01", 0.10, "transport"),
        ("2019-09-01", 0.20, "home"),
    )
    result = get_spending_insights(conn, "2019-09", "2019-10")
    assert result["largest_increase"] == {"categories": ["dining", "groceries"], "difference": 0.20}
    assert result["largest_decrease"] == {"categories": ["home", "transport"], "difference": -0.20}
    assert (result["difference"], result["change_pct"]) == (0, 0)


def test_insights_unchanged_spending(conn):
    add_rows(conn, ("2019-09-01", 15, "dining"), ("2019-10-01", 15, "dining"))
    result = get_spending_insights(conn, "2019-09", "2019-10")
    assert result["largest_increase"] is None
    assert result["largest_decrease"] is None


@pytest.mark.parametrize("refund, base, difference", [(-10, 0, 5), (-15, -5, 10)])
def test_insights_nonpositive_baseline(conn, refund, base, difference):
    add_rows(conn, ("2019-09-01", 10, "dining"), ("2019-09-02", refund, "dining"),
             ("2019-10-01", 5, "dining"))
    result = get_spending_insights(conn, "2019-09", "2019-10")
    row = next(r for r in result["by_category"] if r["category"] == "dining")
    for item in (result, row):
        assert (item["net_a"], item["difference"], item["change_pct"]) == (base, difference, None)
    assert result["largest_increase"] == {"categories": ["dining"], "difference": difference}
    assert result["largest_decrease"] is None


@pytest.mark.parametrize("amount, expected", [(33, 3.12), (35, 9.38)])
def test_insights_percentage_rounds_half_even(conn, amount, expected):
    add_rows(conn, ("2019-09-01", 32, "dining"), ("2019-10-01", amount, "dining"))
    result = get_spending_insights(conn, "2019-09", "2019-10")
    assert result["change_pct"] == expected


@pytest.mark.parametrize("month_a, month_b", [("2019-08", "2019-09"), ("2019-10", "2019-08")])
def test_insights_missing_month(statement, month_a, month_b):
    with pytest.raises(ValueError, match="Insufficient data.*2019-08"):
        get_spending_insights(statement, month_a, month_b)


@pytest.mark.parametrize("invalid", ["2019-9", "2019-13", "2019-09-01"])
def test_insights_invalid_month(statement, invalid):
    with pytest.raises(PeriodError):
        get_spending_insights(statement, "2019-09", invalid)


def test_insights_same_month(statement):
    with pytest.raises(ValueError, match="different months"):
        get_spending_insights(statement, "2019-09", "2019-09")


def test_insights_future_month(statement):
    with pytest.raises(ValueError, match="future month"):
        get_spending_insights(statement, "2019-09", "2019-11")


def test_insights_read_only(statement):
    before = statement.total_changes
    statement.execute("PRAGMA query_only = ON")
    get_spending_insights(statement, "2019-09", "2019-10")
    assert statement.total_changes == before

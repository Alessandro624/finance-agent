from contextlib import closing
from datetime import date
from decimal import Decimal

import pytest

from src import config
from src.finance.forecast import forecast_spending
from src.finance.insights import get_spending_insights
from src.finance.periods import PeriodError
from src.finance.simulation import simulate_spending
from src.ingestion.pipeline import add_transaction
from src.store import db


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect("test", tmp_path)) as connection:
        yield connection


def add_rows(conn, *rows):
    for day, amount, category in rows:
        result = add_transaction(conn, day, amount, category, description=category)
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
        "category": "groceries",
        "net_a": 80,
        "net_b": 120,
        "difference": 40,
        "change_pct": 50,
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
    add_rows(
        conn, ("2019-09-01", 10, "dining"), ("2019-09-02", refund, "dining"), ("2019-10-01", 5, "dining")
    )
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


def test_forecast_default_three_complete_months(statement):
    add_rows(statement, ("2019-07-31", 900, "home"), ("2019-08-01", 27, "dining"))
    result = forecast_spending(statement)
    assert result["method"] == "simple_moving_average"
    assert result["currency"] == "USD"
    assert result["category"] is None
    assert (result["history_months"], result["months_ahead"]) == (3, 1)
    assert result["history_net"] == {"2019-08": 27, "2019-09": 140, "2019-10": 133}
    assert result["forecast_start"] == result["forecast_end"] == "2019-11"
    assert result["monthly_forecast"] == result["total_forecast"] == 100


def test_forecast_category_across_year_end(statement):
    result = forecast_spending(statement, history_months=2, months_ahead=3, category="groceries")
    assert result["category"] == "groceries"
    assert (result["history_months"], result["months_ahead"]) == (2, 3)
    assert result["history_net"] == {"2019-09": 80, "2019-10": 120}
    assert (result["forecast_start"], result["forecast_end"]) == ("2019-11", "2020-01")
    assert (result["monthly_forecast"], result["total_forecast"]) == (100, 300)


def test_forecast_excludes_partial_month_and_later_transactions(statement, monkeypatch):
    monkeypatch.setattr(config, "TODAY", date(2019, 10, 15))
    result = forecast_spending(statement, history_months=1)
    assert result["history_net"] == {"2019-09": 140}
    assert result["forecast_start"] == "2019-11"
    assert result["monthly_forecast"] == 140


@pytest.mark.parametrize(
    "category, september, october, average",
    [
        ("transport", 20, 0, 10),
        ("travel", 0, 3, 1.50),
        ("home", 0, 0, 0),
    ],
)
def test_forecast_absent_category_counts_as_zero(statement, category, september, october, average):
    result = forecast_spending(statement, history_months=2, category=category)
    assert result["history_net"] == {"2019-09": september, "2019-10": october}
    assert result["monthly_forecast"] == average


def test_forecast_missing_month_inside_window(conn):
    add_rows(conn, ("2019-08-01", 40, "dining"), ("2019-10-01", 80, "dining"))
    with pytest.raises(ValueError, match="Insufficient data.*2019-09"):
        forecast_spending(conn)


def test_forecast_refunds_can_exceed_purchases(conn):
    add_rows(conn, ("2019-09-01", 10, "dining"), ("2019-09-02", -20, "dining"), ("2019-10-01", 30, "dining"))
    result = forecast_spending(conn, history_months=2)
    assert result["history_net"] == {"2019-09": -10, "2019-10": 30}
    assert result["monthly_forecast"] == 10


@pytest.mark.parametrize("october, monthly, total", [(1.01, 1.00, 3.00), (1.03, 1.02, 3.06)])
def test_forecast_rounds_monthly_average_before_multiplying(conn, october, monthly, total):
    add_rows(conn, ("2019-09-01", 1, "dining"), ("2019-10-01", october, "dining"))
    result = forecast_spending(conn, history_months=2, months_ahead=3)
    assert (result["monthly_forecast"], result["total_forecast"]) == (monthly, total)


@pytest.mark.parametrize("parameter", ["history_months", "months_ahead"])
@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, "2"])
def test_forecast_invalid_duration(statement, parameter, invalid):
    with pytest.raises(ValueError, match=parameter):
        forecast_spending(statement, **{parameter: invalid})


def test_forecast_unknown_category(statement):
    with pytest.raises(ValueError, match="Unknown category"):
        forecast_spending(statement, history_months=2, category="invalid")


def test_forecast_read_only(statement):
    before = statement.total_changes
    statement.execute("PRAGMA query_only = ON")
    forecast_spending(statement, history_months=2, months_ahead=3)
    assert statement.total_changes == before


def test_simulation_six_months_after_refunds(statement):
    result = simulate_spending(statement, "2019-09", "groceries", 20, months=6)
    assert (result["month"], result["category"], result["currency"]) == ("2019-09", "groceries", "USD")
    assert (result["reduction_pct"], result["months"]) == (20, 6)
    assert (result["base_net"], result["simulated_net"]) == (80, 64)
    assert result["difference"] == -16
    assert (result["monthly_savings"], result["total_savings"]) == (16, 96)


@pytest.mark.parametrize("pct, simulated, savings", [(0, 40, 0), (12.5, 35, 5), (100, 0, 40)])
def test_simulation_default_month_and_percentages(statement, pct, simulated, savings):
    result = simulate_spending(statement, "2019-09", "dining", pct)
    assert result["months"] == 1
    assert (result["base_net"], result["simulated_net"]) == (40, simulated)
    assert result["difference"] == -savings
    assert result["monthly_savings"] == result["total_savings"] == savings


@pytest.mark.parametrize(
    "base, simulated, monthly, total",
    [
        (1.01, 0.51, 0.50, 3.00),
        (1.03, 0.51, 0.52, 3.12),
    ],
)
def test_simulation_rounds_monthly_savings_before_multiplying(conn, base, simulated, monthly, total):
    add_rows(conn, ("2019-09-01", base, "groceries"))
    result = simulate_spending(conn, "2019-09", "groceries", 50, months=6)
    assert result["simulated_net"] == simulated
    assert result["difference"] == -monthly
    assert (result["monthly_savings"], result["total_savings"]) == (monthly, total)


def test_simulation_absent_category_in_populated_month(statement):
    result = simulate_spending(statement, "2019-09", "travel", 20, months=6)
    assert result["base_net"] == result["simulated_net"] == 0
    assert result["difference"] == result["monthly_savings"] == result["total_savings"] == 0


@pytest.mark.parametrize("refund, base", [(-10, 0), (-15, -5)])
def test_simulation_nonpositive_net_spending(conn, refund, base):
    add_rows(conn, ("2019-09-01", 10, "dining"), ("2019-09-02", refund, "dining"))
    result = simulate_spending(conn, "2019-09", "dining", 50, months=3)
    assert result["base_net"] == result["simulated_net"] == base
    assert result["difference"] == result["monthly_savings"] == result["total_savings"] == 0
    if base < 0:
        assert result["note"]


@pytest.mark.parametrize("pct", [-0.01, 100.01, True, "20", None, float("nan"), float("inf")])
def test_simulation_invalid_percentage(statement, pct):
    with pytest.raises(ValueError, match="reduction_pct"):
        simulate_spending(statement, "2019-09", "groceries", pct)


@pytest.mark.parametrize("months", [0, -1, 1.5, True, "6"])
def test_simulation_invalid_duration(statement, months):
    with pytest.raises(ValueError, match="months"):
        simulate_spending(statement, "2019-09", "groceries", 20, months=months)


@pytest.mark.parametrize(
    "month, error, message",
    [
        ("2019-08", ValueError, "Insufficient data.*2019-08"),
        ("2019-11", ValueError, "future month"),
        ("2019-9", PeriodError, "Invalid month"),
    ],
)
def test_simulation_invalid_reference_month(statement, month, error, message):
    with pytest.raises(error, match=message):
        simulate_spending(statement, month, "groceries", 20)


def test_simulation_unknown_category(statement):
    with pytest.raises(ValueError, match="Unknown category"):
        simulate_spending(statement, "2019-09", "invalid", 20)


def test_simulation_read_only(statement):
    before = statement.total_changes
    statement.execute("PRAGMA query_only = ON")
    simulate_spending(statement, "2019-09", "groceries", 20, months=6)
    assert statement.total_changes == before

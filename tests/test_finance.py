"""Unit tests of the deterministic layer (ingestion + finance), on a tiny hand-made statement,
plus one end-to-end check of a real statement against an independent pandas computation.

Run from the finance-agent folder:  python -m pytest -q
"""

import json

import pandas as pd
import pytest

from src import config
from src.finance import alerts, budget, peers, reports, savings
from src.finance.periods import PeriodError
from src.ingestion.loaders import IngestionError
from src.ingestion.normalize import parse_amount
from src.ingestion.pipeline import add_transaction, ingest_file
from src.store import db

STATEMENT = """id;date;amount;merchant_id;merchant_city;merchant_state;mcc;use_chip;errors
1;2019-09-02 10:00:00;$100.00;7;Rome;IT;5411;Chip Transaction;
2;2019-09-03 12:00:00;$40.50;8;Rome;IT;5812;Chip Transaction;
3;2019-09-03 12:30:00;$-10.00;8;Rome;IT;5812;Chip Transaction;
4;2019-09-10 09:00:00;$60.00;9;Rome;IT;5541;Online Transaction;
5;2019-09-11 09:00:00;$999.00;9;Rome;IT;5541;Swipe Transaction;Insufficient Balance
6;2019-10-05 18:00:00;$200.00;7;Rome;IT;5411;Chip Transaction;
7;2019-10-20 20:00:00;$80.00;8;Rome;IT;5812;Chip Transaction;
7;2019-10-20 20:00:00;$80.00;8;Rome;IT;5812;Chip Transaction;
8;not a date;$5.00;8;Rome;IT;5812;Chip Transaction;
"""


@pytest.fixture
def conn(tmp_path):
    c = db.connect("test", tmp_path)
    db.set_profile(c, income_month_cents=100_000, segment=4)  # $1,000 / month, 'balanced'
    path = tmp_path / "bank.csv"
    path.write_text(STATEMENT, encoding="utf-8")
    ingest_file(c, path)
    return c


# --- ingestion ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("$-77.00", -77.0),
        ("12,50 €", 12.5),
        ("1.234,56", 1234.56),
        ("1,234.56", 1234.56),
        ("1,234", 1234.0),
        ("abc", None),
        (None, None),
    ],
)
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == expected


def test_ingestion_report(tmp_path):
    c = db.connect("x", tmp_path)
    path = tmp_path / "bank.csv"
    path.write_text(STATEMENT, encoding="utf-8")
    report = ingest_file(c, path)
    assert report["rows_read"] == 9
    assert report["inserted"] == 6
    assert report["rejected"] == {"failed_transaction": 1, "bad_date": 1, "duplicate_in_file": 1}
    assert ingest_file(c, path)["already_present"] == 6  # idempotent re-ingestion


def test_json_and_missing_columns(tmp_path):
    c = db.connect("j", tmp_path)
    good = tmp_path / "t.json"
    good.write_text(
        json.dumps(
            {"transactions": [{"data": "05/10/2019", "importo": "12,50", "descrizione": "pizzeria da Mario"}]}
        ),
        encoding="utf-8",
    )
    report = ingest_file(c, good)
    assert report["inserted"] == 1 and report["categorized_by"] == {"keywords": 1}
    row = c.execute("SELECT date, amount_cents, category FROM transactions").fetchone()
    assert tuple(row) == ("2019-10-05 00:00:00", 1250, "dining")  # day-first date, decimal comma
    bad = tmp_path / "bad.csv"
    bad.write_text("when,how much\n2019-01-01,3\n", encoding="utf-8")
    with pytest.raises(IngestionError, match="Missing required column"):
        ingest_file(c, bad)


def test_add_transaction(conn):
    assert add_transaction(conn, "2019-10-30", 12, "", "supermarket", "voice")["category"] == "groceries"
    assert add_transaction(conn, "2019-10-30", 12, "", "supermarket", "voice")["ok"] is False  # duplicate
    assert add_transaction(conn, "ieri", 5, "dining")["ok"] is False


# --- reports -----------------------------------------------------------------------------------


def test_summary_totals(conn):
    s = reports.summary(conn, "2019-09-01", "2019-09-30")
    assert s["total"] == {
        "spent": 200.5,
        "refunds": 10.0,
        "net": 190.5,
        "n_purchases": 3,
        "avg_purchase": 66.83,
        "max_purchase": 100.0,
    }
    by = {g["category"]: g for g in s["by_category"]}
    assert by["dining"]["net"] == 30.5 and by["groceries"]["share_pct"] == 52.5


def test_summary_by_month_and_errors(conn):
    months = reports.summary(conn, "2019-09-01", "2019-10-31", group_by="month")["by_month"]
    assert [(m["month"], m["net"]) for m in months] == [("2019-09", 190.5), ("2019-10", 280.0)]
    with pytest.raises(PeriodError):
        reports.summary(conn, "2019-10-31", "2019-09-01")
    with pytest.raises(ValueError):
        reports.summary(conn, group_by="year")


def test_top_expenses(conn):
    assert [t["amount"] for t in reports.top_expenses(conn, "2019-09-01", "2019-10-31", n=2)] == [
        200.0,
        100.0,
    ]


# --- budget & alerts ---------------------------------------------------------------------------


def test_50_30_20_partition(conn):
    b = budget.partition_budget(conn, "50/30/20", history_months=2)
    limits = {a["category"]: a["limit"] for a in b["allocations"]}
    needs = sum(limits[c] for c in config.NEEDS)
    wants = sum(limits[c] for c in config.WANTS)
    assert needs == 500 and wants == 300 and b["savings_target"] == 200
    # needs pool follows the history: groceries ($150/month avg) gets most of it
    assert limits["groceries"] > limits["transport"] > 0


def test_split_never_exceeds_income(conn):
    b = budget.partition_budget(conn, "50/30/20", income=3474.17)
    assert b["total_budget"] + b["savings_target"] == pytest.approx(3474.17)
    assert all(a["limit"] == int(a["limit"]) for a in b["allocations"])


def test_alerts(conn):
    budget.set_budget(conn, "2019-10", {"groceries": 250, "dining": 50})
    a = alerts.check_alerts(conn, "2019-10")
    status = {r["category"]: r["status"] for r in a["details"]}
    assert status == {"groceries": "warning", "dining": "exceeded"}  # 80% and 160%
    with pytest.raises(ValueError, match="No budget"):
        alerts.check_alerts(conn, "2019-08")
    with pytest.raises(ValueError, match="Unknown categories"):
        budget.set_budget(conn, "2019-10", {"pizza": 10})


# --- savings & peers ---------------------------------------------------------------------------


def test_savings_goal(conn):
    g = savings.create_goal(conn, "bike", 600, "2020-04-30", already_saved=100)
    assert g["remaining"] == 500 and g["months_left"] == 6 and g["required_per_month"] == 83.34
    assert savings.add_contribution(conn, "bike", 500)["status"] == "reached"
    with pytest.raises(ValueError, match="already exists"):
        savings.create_goal(conn, "bike", 1, "2020-01-01")
    with pytest.raises(ValueError, match="after today"):
        savings.create_goal(conn, "past", 100, "2019-01-01")


def test_peers(conn):
    p = peers.compare_with_peers(conn, months=2)
    assert p["segment"] == "balanced"
    assert sum(r["user_share_pct"] for r in p["by_category"]) == pytest.approx(100, abs=0.2)


# --- end to end on a real statement --------------------------------------------------------------


@pytest.mark.skipif(
    not (config.STATEMENTS / "user_1971.csv").exists(), reason="run export_statements.py first"
)
def test_real_statement_matches_pandas(tmp_path):
    """Totals computed through ingestion + SQL must equal an independent pandas computation."""
    path = config.STATEMENTS / "user_1971.csv"
    c = db.connect(1971, tmp_path)
    ingest_file(c, path)
    raw = pd.read_csv(path, dtype={"errors": str})
    raw = raw[raw["errors"].isna()]
    raw["amount"] = raw["amount"].str.replace("$", "", regex=False).astype(float)
    for month in ["2018-12", "2019-09"]:
        m = raw[raw["date"].str.startswith(month)]
        s = reports.summary(c, f"{month}-01", f"{month}-{pd.Period(month).days_in_month}")["total"]
        assert s["net"] == pytest.approx(round(m["amount"].sum(), 2))
        assert s["n_purchases"] == int((m["amount"] > 0).sum())


def test_bounds_defaults():
    from src.finance.periods import bounds

    assert bounds(None, "2019-08-31") == ("2019-08-01 00:00:00", "2019-09-01 00:00:00")
    assert bounds("2019-10-05", None)[0] == "2019-10-05 00:00:00"
    assert bounds(None, None)[0] == "2019-10-01 00:00:00"

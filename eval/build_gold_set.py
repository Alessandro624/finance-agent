"""Build the gold set of the agent evaluation: questions + expected answers.

Numeric answers are computed with pandas DIRECTLY from the bank export (independently of the
SQL / finance code used by the tools). Questions that involve budgets, alerts and savings plans use
the tested finance layer, since their "true" value is defined by the 50/30/20 rule implementation.

Users: one test-split user per segment (exported with
    python scripts/export_statements.py --per-segment 1 --split test)

Usage:  python eval/build_gold_set.py      -> data/eval/gold_set.json
"""
import calendar
import json
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.finance import alerts, budget  # noqa: E402
from src.ingestion.categorize import MCC_TO_CATEGORY  # noqa: E402
from src.ingestion.pipeline import ingest_file  # noqa: E402
from src.store import db  # noqa: E402

MONTHS = [f"2018-{m:02d}" for m in range(11, 13)] + [f"2019-{m:02d}" for m in range(1, 10)]
LABELS = {"groceries": "groceries", "dining": "restaurants and bars", "transport": "transport",
          "bills_utilities": "bills and utilities", "health_personal_care": "health and personal care",
          "shopping": "shopping", "money_transfer": "money transfers", "home": "home",
          "entertainment": "entertainment", "travel": "travel", "financial_services": "financial services"}


def month_name(m: str) -> str:
    y, mm = m.split("-")
    return f"{calendar.month_name[int(mm)]} {y}"


def load_statement(user: int) -> pd.DataFrame:
    df = pd.read_csv(config.STATEMENTS / f"user_{user}.csv", dtype={"errors": str})
    df = df[df["errors"].isna()].copy()
    df["amount"] = df["amount"].str.replace("$", "", regex=False).astype(float)
    df["month"] = df["date"].str[:7]
    df["category"] = df["mcc"].map(MCC_TO_CATEGORY).fillna("other")
    return df


def questions_for(user: int, rng: random.Random) -> list[dict]:
    df = load_statement(user)
    m1, m2, m3 = rng.sample(MONTHS, 3)
    out = []

    def q(template, question, expected, kind, scope=None, **extra):
        out.append({"user": user, "template": template, "question": question, "expected": expected,
                    "answer_type": kind, "scope": scope, **extra})

    month = df[df.month == m1]
    q("total_month", f"How much did I spend in total in {month_name(m1)}, net of refunds?",
      round(month.amount.sum(), 2), "number", scope=[m1])

    cats = month[month.amount > 0].groupby("category").amount.sum().sort_values(ascending=False)
    cat = rng.choice([c for c in cats.index[:4] if c in LABELS])
    q("category_month", f"How much did I spend on {LABELS[cat]} in {month_name(m1)}, net of refunds?",
      round(month[month.category == cat].amount.sum(), 2), "number", scope=[m1], category=cat)

    dining = df[(df.month == m2) & (df.category == "dining") & (df.amount > 0)]
    q("count_dining", f"How many purchases did I make at restaurants, bars or fast food in {month_name(m2)}?",
      int(len(dining)), "integer", scope=[m2])

    refunds = df[(df.month == m2) & (df.amount < 0)]
    q("refunds_month", f"How much money did I get back in refunds in {month_name(m2)}?",
      round(-refunds.amount.sum(), 2), "number", scope=[m2])

    t1, t2 = df[df.month == m2].amount.sum(), df[df.month == m3].amount.sum()
    q("compare_months", f"Did I spend more in {month_name(m2)} or in {month_name(m3)}?",
      month_name(m2 if t1 > t2 else m3), "month", scope=[m2, m3], other=month_name(m3 if t1 > t2 else m2))

    last3 = df[df.month.isin(["2019-08", "2019-09", "2019-10"])]
    net_cat = last3.groupby("category").amount.sum().sort_values(ascending=False)
    q("top_category_3m", "Which spending category cost me the most in the last three months (August to October 2019)?",
      net_cat.index[0], "category")

    y2018 = df[df.date.str.startswith("2018")]
    q("avg_month_2018", "What was my average monthly net spending in 2018?",
      round(y2018.amount.sum() / 12, 2), "number")
    q("largest_2018", "What was my single largest purchase in 2018?", round(y2018.amount.max(), 2), "number")

    # budget / savings / alerts: defined by the finance layer (unit-tested against pandas)
    with tempfile.TemporaryDirectory() as d:
        conn = db.init_user(user, d)
        ingest_file(conn, config.STATEMENTS / f"user_{user}.csv")
        b = budget.partition_budget(conn, "50/30/20")
        q("wants_50_30_20", "If I follow the 50/30/20 rule, how much can I spend on wants each month?",
          b["total_by_group"]["wants"], "number")
        budget.set_budget(conn, "2019-10", {a["category"]: a["limit"] for a in b["allocations"]}, "50/30/20")
        exceeded = sorted(r["category"] for r in alerts.check_alerts(conn, "2019-10")["details"]
                          if r["status"] == "exceeded")
        q("alerts_oct", "Set my October 2019 budget with the 50/30/20 rule and tell me which categories "
                        "I have already exceeded.", exceeded, "category_set",
          budget_check={"month": "2019-10", "strategy": "50/30/20", "limits": {a["category"]: a["limit"] for a in b["allocations"]}})
        conn.close()
    target = rng.choice([2400, 3600, 5000, 6000])
    q("savings_goal", f"I want to save ${target} for a new car by 2020-12-31. How much do I need to put "
                      f"aside each month?", ((target * 100 + 13) // 14) / 100, "number")
    return out


def main():
    rng = random.Random(42)
    profiles = json.loads((config.STATEMENTS / "profiles.json").read_text())
    users = sorted(int(u) for u, p in profiles.items() if p["split"] == "test")
    gold = [dict(id=f"q{i:03d}", **q) for i, q in enumerate(
        (q for u in users for q in questions_for(u, rng)), start=1)]
    path = ROOT / "data" / "eval" / "gold_set.json"
    path.write_text(json.dumps(gold, indent=1, default=str), encoding="utf-8")
    print(f"{len(gold)} questions for users {users} -> {path}")
    print(pd.DataFrame(gold).groupby("template").size().to_string())


if __name__ == "__main__":
    main()

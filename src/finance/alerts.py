"""Alert thresholds: compare the spending of a month with its budget.

Status per category:
  ok         below WARNING_THRESHOLD (80%) of the limit
  warning    at least 80% but below 100%
  exceeded   at or above 100%
  at_risk    still below 80%, but the current pace (month in progress) projects it above the limit
  unbudgeted money spent in a category that has no limit
"""

import sqlite3

from src import config
from src.finance.budget import get_budget
from src.finance.periods import month_bounds
from src.finance.reports import monthly_net_by_category
from src.store.db import dollars

SEVERITY = {"exceeded": 0, "warning": 1, "at_risk": 2, "unbudgeted": 3, "ok": 4}


def check_alerts(conn: sqlite3.Connection, month: str | None = None) -> dict:
    """Compare net spending to saved limits. Categories without a limit are reported separately."""
    month = month or config.TODAY.strftime("%Y-%m")
    first, last = month_bounds(month)
    budget = get_budget(conn, month)
    if not budget["limits"]:
        raise ValueError(
            f"No budget set for {month}: use set_strategy_budget for a strategy or set_budget for custom limits if the user requested a new budget."
        )

    # fraction of the month already elapsed (1.0 for past months)
    if first <= config.TODAY < last:
        elapsed = (config.TODAY - first).days + 1
        fraction = elapsed / ((last - first).days + 1)
    else:
        fraction = 1.0

    spent = {c: v[0] for c, v in monthly_net_by_category(conn, [month]).items()}
    rows = []
    for cat in sorted(set(budget["limits"]) | {c for c, v in spent.items() if v > 0}):
        s, limit = spent.get(cat, 0), budget["limits"].get(cat)
        projected = round(s / fraction) if fraction < 1 else s
        if limit is None:
            status, pct = "unbudgeted", None
        else:
            limit_c = round(limit * 100)
            pct = round(100 * s / limit_c, 1) if limit_c else (0.0 if s <= 0 else float("inf"))
            if pct >= 100 * config.EXCEEDED_THRESHOLD:
                status = "exceeded"
            elif pct >= 100 * config.WARNING_THRESHOLD:
                status = "warning"
            elif projected > limit_c:
                status = "at_risk"
            else:
                status = "ok"
        rows.append(
            {
                "category": cat,
                "spent": dollars(s),
                "limit": limit,
                "used_pct": pct,
                "projected_end_of_month": dollars(projected) if fraction < 1 else None,
                "status": status,
            }
        )
    rows.sort(key=lambda r: (SEVERITY[r["status"]], -(r["used_pct"] or 0)))
    total_spent = sum(max(v, 0) for v in spent.values())
    return {
        "month": month,
        "month_elapsed_pct": round(100 * fraction, 1),
        "total_spent": dollars(total_spent),
        "total_budget": budget["total"],
        "total_used_pct": round(100 * total_spent / (budget["total"] * 100), 1) if budget["total"] else None,
        "alerts": [r for r in rows if r["status"] != "ok"],
        "ok": [r["category"] for r in rows if r["status"] == "ok"],
        "details": rows,
    }

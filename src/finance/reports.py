"""Expense computation and reporting: totals, per-category / per-period summaries.

Conventions: 'spent' = sum of purchases, 'refunds' = money returned (positive number),
'net' = spent - refunds. Every function returns plain dicts with dollar amounts rounded to cents.
"""

import sqlite3
from datetime import date, timedelta

from src.finance.periods import bounds, month_bounds
from src.store.db import cents, dollars

GROUPS = {
    "category": "category",
    "month": "substr(date, 1, 7)",
    "week": "strftime('%Y-W%W', date)",
    "day": "substr(date, 1, 10)",
    "weekday": "CASE strftime('%w', date) WHEN '0' THEN '7-Sun' WHEN '1' THEN '1-Mon' WHEN '2' THEN '2-Tue' "
    "WHEN '3' THEN '3-Wed' WHEN '4' THEN '4-Thu' WHEN '5' THEN '5-Fri' ELSE '6-Sat' END",
}

_AGG = """SUM(CASE WHEN amount_cents > 0 THEN amount_cents ELSE 0 END) AS spent,
          -SUM(CASE WHEN amount_cents < 0 THEN amount_cents ELSE 0 END) AS refunds,
          SUM(amount_cents > 0) AS n_purchases,
          MAX(amount_cents) AS max_purchase"""


def _row(r) -> dict:
    n = r["n_purchases"] or 0
    return {
        "spent": dollars(r["spent"]),
        "refunds": dollars(r["refunds"]),
        "net": dollars((r["spent"] or 0) - (r["refunds"] or 0)),
        "n_purchases": n,
        "avg_purchase": dollars((r["spent"] or 0) / n) if n else 0.0,
        "max_purchase": dollars(r["max_purchase"]) if n else 0.0,
    }


def summary(
    conn: sqlite3.Connection,
    start: str | None = None,
    end: str | None = None,
    group_by: str | None = "category",
    category: str | None = None,
) -> dict:
    """Totals for [start, end], optionally grouped by category / month / week / day / weekday."""
    if group_by and group_by not in GROUPS:
        raise ValueError(f"group_by must be one of {list(GROUPS)} or null.")
    lo, hi = bounds(start, end)
    where, params = "date >= ? AND date < ?", [lo, hi]
    if category:
        where += " AND category = ?"
        params.append(category)
    total = conn.execute(f"SELECT {_AGG} FROM transactions WHERE {where}", params).fetchone()
    result = {"period": {"start": lo[:10], "end": _prev_day(hi)}, "category": category, "total": _row(total)}
    first, last = date.fromisoformat(lo[:10]), date.fromisoformat(_prev_day(hi))
    n_months = (last.year - first.year) * 12 + last.month - first.month + 1
    if n_months > 1:  # averages are computed here, never by the model
        result["months_in_period"] = n_months
        result["avg_net_per_month"] = dollars(((total["spent"] or 0) - (total["refunds"] or 0)) / n_months)
    if group_by:
        key = GROUPS[group_by]
        rows = conn.execute(
            f"SELECT {key} AS k, {_AGG} FROM transactions WHERE {where} "
            f"GROUP BY k ORDER BY {'(spent - refunds) DESC, k' if group_by == 'category' else 'k'}",
            params,
        )
        net_total = (total["spent"] or 0) - (total["refunds"] or 0)
        groups = []
        for r in rows:
            g = {group_by: r["k"], **_row(r)}
            g["share_pct"] = (
                round(100 * ((r["spent"] or 0) - (r["refunds"] or 0)) / net_total, 1) if net_total else 0.0
            )
            groups.append(g)
        result["by_" + group_by] = groups
    return result


def _prev_day(hi: str) -> str:
    return str(date.fromisoformat(hi[:10]) - timedelta(days=1))


def top_expenses(
    conn: sqlite3.Connection,
    start: str | None = None,
    end: str | None = None,
    n: int = 5,
    category: str | None = None,
) -> list[dict]:
    """The n largest purchases of the period."""
    lo, hi = bounds(start, end)
    where, params = "date >= ? AND date < ? AND amount_cents > 0", [lo, hi]
    if category:
        where += " AND category = ?"
        params.append(category)
    rows = conn.execute(
        f"SELECT date, amount_cents, category, description, city, mcc FROM transactions "
        f"WHERE {where} ORDER BY amount_cents DESC LIMIT ?",
        params + [int(n)],
    )
    return [
        {
            "date": r["date"][:10],
            "amount": dollars(r["amount_cents"]),
            "category": r["category"],
            "description": r["description"],
            "city": r["city"],
        }
        for r in rows
    ]


def find_transactions(
    conn: sqlite3.Connection,
    start: str | None = None,
    end: str | None = None,
    category: str | None = None,
    text: str | None = None,
    city: str | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    limit: int = 20,
) -> dict:
    """Structured search over the transactions (agentic retrieval on the user's own data)."""
    lo, hi = bounds(start or (None if end else "1900-01-01"), end)
    where, params = ["date >= ?", "date < ?"], [lo, hi]
    if category:
        where.append("category = ?")
        params.append(category)
    if text:  # 'a|b' = a OR b (models often write alternatives)
        alts = [t.strip() for t in text.split("|") if t.strip()]
        where.append("(" + " OR ".join(["description LIKE ?"] * len(alts)) + ")")
        params += [f"%{t}%" for t in alts]
    if city:
        where.append("city LIKE ?")
        params.append(f"%{city}%")
    if min_amount is not None:
        where.append("amount_cents >= ?")
        params.append(round(min_amount * 100))
    if max_amount is not None:
        where.append("amount_cents <= ?")
        params.append(round(max_amount * 100))
    cond = " AND ".join(where)
    n = conn.execute(f"SELECT COUNT(*) FROM transactions WHERE {cond}", params).fetchone()[0]
    rows = conn.execute(
        f"SELECT date, amount_cents, category, description, city, channel FROM transactions "
        f"WHERE {cond} ORDER BY date DESC LIMIT ?",
        params + [max(1, min(int(limit), 50))],
    )
    return {
        "matches": n,
        "shown": [
            {
                "date": r["date"][:16],
                "amount": dollars(r["amount_cents"]),
                "category": r["category"],
                "description": r["description"],
                "city": r["city"],
                "channel": r["channel"],
            }
            for r in rows
        ],
    }


def monthly_net_by_category(conn: sqlite3.Connection, months: list[str]) -> dict[str, list[int]]:
    """{category: [net cents of each month]} for the given 'YYYY-MM' months (used by budget & alerts)."""
    rows = conn.execute(
        f"SELECT substr(date,1,7) AS m, category, SUM(amount_cents) AS net FROM transactions "
        f"WHERE substr(date,1,7) IN ({','.join('?' * len(months))}) GROUP BY m, category",
        months,
    )
    out: dict[str, list[int]] = {}
    for r in rows:
        out.setdefault(r["category"], [0] * len(months))[months.index(r["m"])] = r["net"]
    return out


def compare_months(conn: sqlite3.Connection, month_a: str, month_b: str) -> dict:
    """Compare net spending in two calendar months, including refunds and ties."""

    def net(month):
        start, end = month_bounds(month)
        return cents(summary(conn, str(start), str(end), None)["total"]["net"])

    a, b = net(month_a), net(month_b)
    return {
        "month_a": month_a,
        "month_b": month_b,
        "net_a": dollars(a),
        "net_b": dollars(b),
        "higher_month": month_a if a > b else month_b if b > a else None,
        "difference": dollars(abs(a - b)),
        "is_equal": a == b,
    }

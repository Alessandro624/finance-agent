import sqlite3
from datetime import timedelta
from decimal import ROUND_HALF_EVEN, Decimal

from src import config
from src.finance.periods import month_bounds
from src.finance.reports import monthly_net_by_category
from src.store.db import dollars


def require_month_data(conn: sqlite3.Connection, month: str) -> None:
    first, last = month_bounds(month)
    if first > config.TODAY:
        raise ValueError(f"Cannot use a future month as spending history: {month}.")

    # A purchase and a matching refund can add up to zero in a populated month.
    row = conn.execute(
        "SELECT 1 FROM transactions WHERE date >= ? AND date < ? LIMIT 1",
        (first.isoformat(), (last + timedelta(days=1)).isoformat()),
    ).fetchone()
    if row is None:
        raise ValueError(f"Insufficient data: no transactions for {month}.")


def _change_pct(base: int, difference: int) -> float | None:
    if base <= 0:
        return None
    pct = Decimal(100 * difference) / base
    return float(pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))


def _extreme(changes: dict[str, int], *, increase: bool) -> dict | None:
    value = max(changes.values()) if increase else min(changes.values())
    if (increase and value <= 0) or (not increase and value >= 0):
        return None
    categories = sorted(cat for cat, change in changes.items() if change == value)
    return {"categories": categories, "difference": dollars(value)}


def get_spending_insights(conn: sqlite3.Connection, month_a: str, month_b: str) -> dict:
    """Compare net spending in month B against A and keep every category tied for either extreme."""
    if month_a == month_b:
        raise ValueError("Choose two different months to compare spending.")
    require_month_data(conn, month_a)
    require_month_data(conn, month_b)

    # Keep sums, differences and tie comparisons in integer cents.
    net = monthly_net_by_category(conn, [month_a, month_b])
    total_a = total_b = 0
    changes = {}
    details = []
    for category in sorted(set(config.CATEGORIES) | set(net)):
        a, b = net.get(category, (0, 0))
        total_a += a
        total_b += b
        changes[category] = b - a
        details.append(
            {
                "category": category,
                "net_a": dollars(a),
                "net_b": dollars(b),
                "difference": dollars(b - a),
                "change_pct": _change_pct(a, b - a),
            }
        )

    return {
        "month_a": month_a,
        "month_b": month_b,
        "currency": config.CURRENCY,
        "net_a": dollars(total_a),
        "net_b": dollars(total_b),
        "difference": dollars(total_b - total_a),
        "change_pct": _change_pct(total_a, total_b - total_a),
        "largest_increase": _extreme(changes, increase=True),
        "largest_decrease": _extreme(changes, increase=False),
        "by_category": details,
    }

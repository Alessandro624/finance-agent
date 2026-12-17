import sqlite3
from decimal import ROUND_HALF_EVEN, Decimal

from src import config
from src.finance.insights import require_month_data
from src.finance.reports import monthly_net_by_category
from src.store.db import dollars


def simulate_spending(
    conn: sqlite3.Connection,
    month: str,
    category: str,
    reduction_pct: float,
    months: int = 1,
) -> dict:
    """Repeat a hypothetical monthly cut. Net refunds yield zero savings. Round half-even before scaling."""
    if category not in config.CATEGORIES:
        raise ValueError(f"Unknown category '{category}'. Valid categories: {config.CATEGORIES}")
    if type(reduction_pct) not in (int, float) or not 0 <= reduction_pct <= 100:
        raise ValueError("reduction_pct must be a finite number between 0 and 100.")
    if type(months) is not int or months <= 0:
        raise ValueError("months must be a positive integer.")

    require_month_data(conn, month)
    net = monthly_net_by_category(conn, [month])
    base_cents = net.get(category, [0])[0]
    reduction = Decimal(max(0, base_cents)) * Decimal(str(reduction_pct)) / 100
    monthly_cents = int(reduction.to_integral_value(rounding=ROUND_HALF_EVEN))

    result = {
        "month": month,
        "category": category,
        "currency": config.CURRENCY,
        "reduction_pct": reduction_pct,
        "months": months,
        "base_net": dollars(base_cents),
        "simulated_net": dollars(base_cents - monthly_cents),
        "difference": dollars(-monthly_cents),
        "monthly_savings": dollars(monthly_cents),
        "total_savings": dollars(monthly_cents * months),
        "assumption": "The same category spending and reduction repeat each month.",
    }
    if base_cents < 0:
        result["note"] = "Refunds exceed purchases. There is no positive net spending to reduce."
    return result

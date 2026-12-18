import sqlite3
from datetime import timedelta
from decimal import ROUND_HALF_EVEN, Decimal

from src import config
from src.finance.insights import require_month_data
from src.finance.periods import current_month, last_full_months, month_bounds, shift_month
from src.finance.reports import monthly_net_by_category
from src.store.db import dollars


def forecast_spending(
    conn: sqlite3.Connection,
    history_months: int = 3,
    months_ahead: int = 1,
    category: str | None = None,
) -> dict:
    """Project the mean of complete months. Round to cents with half-even before multiplying by the horizon."""
    for name, value in (("history_months", history_months), ("months_ahead", months_ahead)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if category is not None and category not in config.CATEGORIES:
        raise ValueError(f"Unknown category '{category}'. Valid categories: {config.CATEGORIES}")

    reference = current_month()
    forecast_end = shift_month(reference, months_ahead)
    month_bounds(forecast_end)
    until = config.TODAY + timedelta(days=1)
    month_bounds(shift_month(until.isoformat()[:7], -history_months))
    window = last_full_months(history_months, until=until)
    for month in window:
        require_month_data(conn, month)

    net = monthly_net_by_category(conn, window)
    if category is None:
        amounts = [sum(values) for values in zip(*net.values())]
    else:
        amounts = net.get(category, [0] * history_months)

    mean = Decimal(sum(amounts)) / history_months
    monthly_cents = int(mean.to_integral_value(rounding=ROUND_HALF_EVEN))

    return {
        "method": "simple_moving_average",
        "assumption": "Monthly net spending stays at the historical average.",
        "currency": config.CURRENCY,
        "category": category,
        "history_months": history_months,
        "history_net": {month: dollars(amount) for month, amount in zip(window, amounts, strict=True)},
        "months_ahead": months_ahead,
        "forecast_start": shift_month(reference, 1),
        "forecast_end": forecast_end,
        "monthly_forecast": dollars(monthly_cents),
        "total_forecast": dollars(monthly_cents * months_ahead),
    }

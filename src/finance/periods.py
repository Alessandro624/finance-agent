"""Date helpers shared by the finance modules. All periods are inclusive [start, end]."""

import calendar
import re
from datetime import date, timedelta

from src import config


class PeriodError(ValueError):
    pass


def to_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value[:10])
    except (TypeError, ValueError):
        raise PeriodError(f"Invalid date '{value}': use YYYY-MM-DD.") from None


def month_bounds(month: str) -> tuple[date, date]:
    """'2019-10' -> (2019-10-01, 2019-10-31)"""
    try:
        if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month):
            raise ValueError("Invalid month")
        y, m = map(int, month.split("-"))
        return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])
    except (ValueError, AttributeError):
        raise PeriodError(f"Invalid month '{month}': use YYYY-MM.") from None


def current_month() -> str:
    return config.TODAY.strftime("%Y-%m")


def shift_month(month: str, n: int) -> str:
    y, m = map(int, month.split("-"))
    idx = y * 12 + (m - 1) + n
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


def last_full_months(n: int, until: date | None = None) -> list[str]:
    """The n complete months before the month of `until` (default: config.TODAY)."""
    until = until or config.TODAY
    this = until.strftime("%Y-%m")
    return [shift_month(this, -i) for i in range(n, 0, -1)]


def months_between(start: date, end: date) -> int:
    """Whole months from start to end (deadline month included if not yet started)."""
    return max(0, (end.year - start.year) * 12 + end.month - start.month)


def period_endpoint(value: str, *, end: bool = False) -> date:
    """Expand unambiguous month/year precision only for reporting endpoints."""
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}", value):
        return month_bounds(value)[int(end)]
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}", value):
        return to_date(value + ("-12-31" if end else "-01-01"))
    return to_date(value)


def bounds(start: str | None, end: str | None) -> tuple[str, str]:
    """SQL bounds for an inclusive period. Defaults: no dates -> current month up to TODAY;
    only `end` -> the month of `end` (a model asking 'up to 2019-08-31' means August);
    only `start` -> from `start` up to TODAY."""
    e = period_endpoint(end, end=True) if end else config.TODAY
    s = (
        period_endpoint(start)
        if start
        else (period_endpoint(end) if end and re.fullmatch(r"[0-9]{4}", end) else e.replace(day=1))
    )
    if s > e:
        raise PeriodError(f"Start {s} is after end {e}.")
    return f"{s} 00:00:00", f"{e + timedelta(days=1)} 00:00:00"

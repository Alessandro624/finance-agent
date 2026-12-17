"""Budget partitioning across spending categories.

Strategies (all return monthly limits per category + a savings target):
  * '50/30/20'  : 50% of income to needs, 30% to wants, 20% to savings; each pool is split across its
                  categories proportionally to the user's own history (equal split with no history).
  * 'historical': each category gets the user's average net spending of the last months.
  * 'peers'     : the spending mix of the user's segment (median shares), scaled to the income
                  left after the savings target.
"""

import sqlite3

import pandas as pd

from src import config
from src.finance.periods import last_full_months, month_bounds
from src.finance.reports import monthly_net_by_category
from src.store.db import cents, dollars, get_profile, income_month_cents

STRATEGIES = ["50/30/20", "historical", "peers"]


def _split(pool: int, weights: dict[str, float]) -> dict[str, int]:
    """Split `pool` cents proportionally to weights, in whole dollars (largest remainder method).
    The result never exceeds the pool; the cents that do not make a whole dollar stay unassigned
    and end up in the savings target."""
    total = sum(weights.values())
    if total <= 0:
        weights, total = {k: 1.0 for k in weights}, float(len(weights))
    raw = {k: pool * w / total for k, w in weights.items()}
    out = {k: int(v // 100) * 100 for k, v in raw.items()}
    leftover = pool - sum(out.values())
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True):
        if leftover < 100:
            break
        out[k] += 100
        leftover -= 100
    return out


def historical_average(conn: sqlite3.Connection, months: int = 6) -> dict[str, int]:
    """Average monthly net spending per category (cents) over the last `months` full months."""
    window = last_full_months(months)
    per_month = monthly_net_by_category(conn, window)
    return {c: max(0, round(sum(v) / months)) for c, v in per_month.items()}


def partition_budget(
    conn: sqlite3.Connection,
    strategy: str = "50/30/20",
    income: float | None = None,
    savings_rate: float = 0.20,
    history_months: int = 6,
) -> dict:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Use one of {STRATEGIES}.")
    income_c = cents(income) if income is not None else income_month_cents(conn)
    if not income_c:
        raise ValueError("Monthly income unknown: pass `income` or store it in the profile.")
    hist = historical_average(conn, history_months)
    notes = []

    if strategy == "50/30/20":
        needs = _split(round(income_c * 0.50), {c: hist.get(c, 0) for c in config.NEEDS})
        wants = _split(round(income_c * 0.30), {c: hist.get(c, 0) for c in config.WANTS})
        limits, savings = {**needs, **wants}, income_c - sum(needs.values()) - sum(wants.values())
    elif strategy == "historical":
        limits = {c: round(hist.get(c, 0), -2) for c in config.CATEGORIES}
        savings = income_c - sum(limits.values())
        if savings < 0:
            notes.append("Historical spending exceeds income: this budget implies a monthly deficit.")
    else:  # peers
        segment = get_profile(conn).get("segment")
        if segment is None:
            raise ValueError("The user has no segment: 'peers' strategy unavailable, use '50/30/20'.")
        prof = pd.read_csv(config.PROCESSED / "segment_profiles.csv", index_col="segment").loc[int(segment)]
        shares = {c: float(prof.get(f"share_{c}", 0)) for c in config.CATEGORIES}
        limits = _split(round(income_c * (1 - savings_rate)), shares)
        savings = income_c - sum(limits.values())
        notes.append(f"Mix based on the median of segment '{prof['name']}' ({int(prof['n_clients'])} users).")

    allocations = [
        {
            "category": c,
            "limit": dollars(limits.get(c, 0)),
            "historical_avg": dollars(hist.get(c, 0)),
            "group": "need" if c in config.NEEDS else "want",
        }
        for c in config.CATEGORIES
    ]
    allocations.sort(key=lambda a: a["limit"], reverse=True)
    by_group = {
        "needs": dollars(sum(limits.get(c, 0) for c in config.NEEDS)),
        "wants": dollars(sum(limits.get(c, 0) for c in config.WANTS)),
    }
    return {
        "strategy": strategy,
        "income_month": dollars(income_c),
        "total_by_group": by_group,
        "total_budget": dollars(sum(limits.values())),
        "savings_target": dollars(savings),
        "historical_total": dollars(sum(hist.values())),
        "history_months": history_months,
        "allocations": allocations,
        "notes": notes,
    }


def set_budget(
    conn: sqlite3.Connection, month: str, allocations: dict[str, float], strategy: str = "custom"
) -> dict:
    """Save the monthly limits {category: dollars} for 'YYYY-MM' (replaces the previous ones)."""
    month_bounds(month)  # validates the format
    unknown = [c for c in allocations if c not in config.CATEGORIES]
    if unknown:
        raise ValueError(f"Unknown categories {unknown}. Valid: {config.CATEGORIES}")
    negative = [c for c, v in allocations.items() if v < 0]
    if negative:
        raise ValueError(f"Negative limits for {negative}.")
    rows = [(month, c, cents(v), strategy) for c, v in allocations.items()]
    conn.execute("DELETE FROM budgets WHERE month = ?", (month,))
    conn.executemany("INSERT INTO budgets(month, category, limit_cents, strategy) VALUES (?, ?, ?, ?)", rows)
    conn.commit()
    return get_budget(conn, month)


def get_budget(conn: sqlite3.Connection, month: str) -> dict:
    rows = conn.execute(
        "SELECT category, limit_cents, strategy FROM budgets WHERE month = ? ORDER BY limit_cents DESC",
        (month,),
    ).fetchall()
    return {
        "month": month,
        "strategy": rows[0]["strategy"] if rows else None,
        "total": dollars(sum(r["limit_cents"] for r in rows)),
        "limits": {r["category"]: dollars(r["limit_cents"]) for r in rows},
    }

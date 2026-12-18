"""Comparison with similar users: the user's spending mix vs the median of their segment
(segments built by scripts/segment_clients.py over all the clients of the dataset)."""

import sqlite3

import pandas as pd

from src import config
from src.finance.periods import last_full_months
from src.finance.reports import monthly_net_by_category
from src.store.db import get_profile, income_month_cents


def compare_with_peers(conn: sqlite3.Connection, months: int = 12) -> dict:
    """Compare spending shares against medians for the account's assigned segment."""
    segment = get_profile(conn).get("segment")
    if segment is None:
        raise ValueError("The user has no segment: peer comparison unavailable.")
    peers = pd.read_csv(config.PROCESSED / "segment_profiles.csv", index_col="segment").loc[int(segment)]

    window = last_full_months(months)
    per_cat = {c: max(0, sum(v)) for c, v in monthly_net_by_category(conn, window).items()}
    total = sum(per_cat.values())
    if total == 0:
        raise ValueError(f"No spending in the last {months} months to compare.")

    rows = []
    for c in config.CATEGORIES:
        user_pct = 100 * per_cat.get(c, 0) / total
        peer_pct = 100 * float(peers.get(f"share_{c}", 0))
        rows.append(
            {
                "category": c,
                "user_share_pct": round(user_pct, 1),
                "peers_share_pct": round(peer_pct, 1),
                "difference_pts": round(user_pct - peer_pct, 1),
            }
        )
    rows.sort(key=lambda r: r["difference_pts"], reverse=True)

    income = income_month_cents(conn)
    user_ratio = (total / months) / income if income else None
    return {
        "segment": peers["name"],
        "segment_size": int(peers["n_clients"]),
        "months_compared": months,
        "user_spend_to_income_pct": round(100 * user_ratio, 1) if user_ratio else None,
        "peers_spend_to_income_pct": round(100 * float(peers["spend_ratio"]), 1),
        "above_peers": [r for r in rows if r["difference_pts"] >= 2][:3],
        "below_peers": [r for r in rows[::-1] if r["difference_pts"] <= -2][:3],
        "by_category": rows,
    }

"""Savings plan definition and tracking."""

import math
import sqlite3
from datetime import date

from src import config
from src.finance.periods import last_full_months, months_between, shift_month, to_date
from src.finance.reports import monthly_net_by_category
from src.store.db import cents, dollars, income_month_cents


def _goal(conn: sqlite3.Connection, name: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM savings_goals WHERE name = ?", (name,)).fetchone()
    if row is None:
        names = [r["name"] for r in conn.execute("SELECT name FROM savings_goals")]
        raise ValueError(f"No savings goal named '{name}'. Existing goals: {names or 'none'}.")
    return row


def average_surplus(conn: sqlite3.Connection, months: int = 3) -> int | None:
    """Income minus average net spending of the last `months` full months (cents/month)."""
    income = income_month_cents(conn)
    if income is None:
        return None
    window = last_full_months(months)
    spent = sum(sum(v) for v in monthly_net_by_category(conn, window).values())
    return income - round(spent / months)


def preview_goal(target: float, deadline: str, already_saved: float = 0.0) -> dict:
    """Round the required monthly contribution up to a whole cent so the target can be met."""
    if not all(math.isfinite(v) for v in (target, already_saved)) or target <= 0 or already_saved < 0:
        raise ValueError("Invalid savings amounts.")
    end = to_date(deadline)
    if end <= config.TODAY:
        raise ValueError("Deadline must be in the future.")
    months = months_between(config.TODAY, end)
    remaining = max(0, cents(target) - cents(already_saved))
    return {
        "target": dollars(cents(target)),
        "remaining": dollars(remaining),
        "deadline": str(end),
        "months_left": months,
        "required_per_month": dollars(math.ceil(remaining / max(1, months))),
    }


def create_goal(
    conn: sqlite3.Connection, name: str, target: float, deadline: str, already_saved: float = 0.0
) -> dict:
    deadline_d = to_date(deadline)
    if deadline_d <= config.TODAY:
        raise ValueError(f"The deadline must be after today ({config.TODAY}).")
    if target <= 0:
        raise ValueError("The target must be a positive amount.")
    try:
        cur = conn.execute(
            "INSERT INTO savings_goals(name, target_cents, deadline, created) VALUES (?, ?, ?, ?)",
            (name, cents(target), str(deadline_d), str(config.TODAY)),
        )
    except sqlite3.IntegrityError:
        raise ValueError(f"A goal named '{name}' already exists: choose another name.") from None
    if already_saved > 0:
        conn.execute(
            "INSERT INTO savings_contributions(goal_id, date, amount_cents) VALUES (?, ?, ?)",
            (cur.lastrowid, str(config.TODAY), cents(already_saved)),
        )
    conn.commit()
    return goal_progress(conn, name)


def add_contribution(conn: sqlite3.Connection, name: str, amount: float, on: str | None = None) -> dict:
    goal = _goal(conn, name)
    conn.execute(
        "INSERT INTO savings_contributions(goal_id, date, amount_cents) VALUES (?, ?, ?)",
        (goal["id"], str(to_date(on) if on else config.TODAY), cents(amount)),
    )
    conn.commit()
    return goal_progress(conn, name)


def goal_progress(conn: sqlite3.Connection, name: str) -> dict:
    """Compare the required monthly contribution with the account's recent surplus."""
    goal = _goal(conn, name)
    saved = conn.execute(
        "SELECT COALESCE(SUM(amount_cents), 0) FROM savings_contributions WHERE goal_id = ?", (goal["id"],)
    ).fetchone()[0]
    target, deadline = goal["target_cents"], date.fromisoformat(goal["deadline"])
    remaining = max(0, target - saved)
    months_left = months_between(config.TODAY, deadline)
    required = math.ceil(remaining / months_left) if months_left else remaining
    surplus = average_surplus(conn)

    # Earliest deadline first; reserve the monthly requirement of earlier goals.
    available = surplus
    if surplus is not None:
        earlier = conn.execute(
            """SELECT g.target_cents, g.deadline,
            COALESCE(SUM(c.amount_cents), 0) AS saved
            FROM savings_goals g LEFT JOIN savings_contributions c ON c.goal_id = g.id
            WHERE g.deadline < ? OR (g.deadline = ? AND g.id < ?) GROUP BY g.id""",
            (goal["deadline"], goal["deadline"], goal["id"]),
        )
        reserved = sum(
            math.ceil(
                max(0, r["target_cents"] - r["saved"])
                / max(1, months_between(config.TODAY, date.fromisoformat(r["deadline"])))
            )
            for r in earlier
        )
        available = max(0, surplus - reserved)

    if remaining == 0:
        status, eta = "reached", None
    elif available is None or available <= 0:
        status, eta = "not_reachable_at_current_pace", None
    else:
        months_needed = math.ceil(remaining / available)
        eta = shift_month(config.TODAY.strftime("%Y-%m"), months_needed)
        status = "on_track" if months_needed <= months_left else "behind"
    return {
        "goal": goal["name"],
        "target": dollars(target),
        "saved": dollars(saved),
        "remaining": dollars(remaining),
        "progress_pct": round(100 * saved / target, 1),
        "deadline": goal["deadline"],
        "months_left": months_left,
        "required_per_month": dollars(required),
        "avg_monthly_surplus_last_3m": dollars(surplus) if surplus is not None else None,
        "allocated_monthly_surplus": dollars(available) if available is not None else None,
        "status": status,
        "estimated_completion_month": eta,
    }


def list_goals(conn: sqlite3.Connection) -> list[dict]:
    return [
        goal_progress(conn, r["name"])
        for r in conn.execute("SELECT name FROM savings_goals ORDER BY deadline")
    ]

"""SQLite access layer. Only parameterized queries: the LLM never writes SQL."""

import sqlite3
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from src import config


def cents(x: float) -> int:
    """Dollars -> integer cents, rounding half away from zero."""
    amount = Decimal(str(x))
    if not amount.is_finite():
        raise ValueError("Amount must be finite.")
    return int((amount * 100).to_integral_value(rounding=ROUND_HALF_UP))


def dollars(c: int | None) -> float:
    return round((c or 0) / 100, 2)


def connect(user: str | int, db_dir: Path | None = None) -> sqlite3.Connection:
    """Open (and create if needed) the database of a user, e.g. connect(1971)."""
    db_dir = Path(db_dir or config.DB_DIR)
    db_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_dir / f"user_{user}.db")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(config.SCHEMA.read_text(encoding="utf-8"))
    return conn


def set_profile(conn: sqlite3.Connection, **values) -> None:
    conn.executemany(
        "INSERT INTO profile(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        [(k, str(v)) for k, v in values.items()],
    )
    conn.commit()


def get_profile(conn: sqlite3.Connection) -> dict[str, str]:
    return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM profile")}


def income_month_cents(conn: sqlite3.Connection) -> int | None:
    value = get_profile(conn).get("income_month_cents")
    return int(value) if value else None


def init_user(user: int, db_dir: Path | None = None) -> sqlite3.Connection:
    """Create the database of a dataset user and store the profile exported in profiles.json."""
    import json

    profiles = json.loads((config.STATEMENTS / "profiles.json").read_text(encoding="utf-8"))
    p = profiles[str(user)]
    conn = connect(user, db_dir)
    set_profile(
        conn,
        user_id=user,
        income_month_cents=cents(p["yearly_income"] / 12),
        total_debt_cents=cents(p["total_debt"]),
        credit_score=p["credit_score"],
        age=p["age"],
        segment=p["segment"],
        segment_name=p["segment_name"],
    )
    return conn

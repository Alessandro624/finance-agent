"""Document ingestion pipeline: file -> load -> normalize -> validate -> categorize -> dedup -> store.

from src.store import db
from src.ingestion.pipeline import ingest_file
conn = db.connect(1971)
print(ingest_file(conn, "data/statements/user_1971.csv"))
"""

import hashlib
import sqlite3
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.ingestion.categorize import categorize
from src.ingestion.loaders import read_file
from src.ingestion.normalize import normalize
from src.store.db import cents


def _hash(row) -> str:
    """Dedup key. Uses the bank's own transaction id when present, else date+amount+merchant."""
    key = (
        f"id:{row.external_id}"
        if row.external_id
        else f"{row.date:%Y-%m-%d %H:%M}|{row.amount_cents}|{row.merchant_id or row.description or ''}"
    )
    return hashlib.sha1(key.encode()).hexdigest()


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Split good rows from rejected ones, counting the reason of each rejection."""
    reasons = {
        "bad_date": df["date"].isna(),
        "bad_amount": df["amount"].isna() | (df["amount"] == 0),
        "failed_transaction": df["errors"].notna(),  # declined by the bank: not a real expense
    }
    bad = pd.concat(reasons, axis=1)
    first_reason = bad.idxmax(axis=1).where(bad.any(axis=1))
    return df[~bad.any(axis=1)].copy(), first_reason.value_counts().to_dict()


def prepare(path: str | Path, llm_fallback: Callable[[str], str] | None = None):
    """Run every step except storage. Returns (clean rows, rejected counts, rows read)."""
    raw = read_file(path)
    df, rejected = validate(normalize(raw))
    df = categorize(df, llm_fallback)
    df["amount_cents"] = df["amount"].map(cents)
    df["hash"] = [_hash(r) for r in df.itertuples()]
    before = len(df)
    df = df.drop_duplicates("hash")  # duplicates inside the same file
    if before > len(df):
        rejected["duplicate_in_file"] = before - len(df)
    return df, rejected, len(raw)


def ingest_file(
    conn: sqlite3.Connection, path: str | Path, llm_fallback: Callable[[str], str] | None = None
) -> dict:
    """Ingest a CSV/JSON bank export into the user's database and return a short report."""
    df, rejected, n_read = prepare(path, llm_fallback)
    rows = [
        (
            r.date.strftime("%Y-%m-%d %H:%M:%S"),
            r.amount_cents,
            r.category,
            r.description,
            r.merchant_id,
            r.city,
            r.state,
            None if pd.isna(r.mcc) else int(r.mcc),
            r.channel,
            Path(path).name,
            r.hash,
        )
        for r in df.itertuples()
    ]
    before = conn.total_changes
    conn.executemany(
        """INSERT OR IGNORE INTO transactions
        (date, amount_cents, category, description, merchant_id, city, state, mcc, channel, source, hash)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    inserted = conn.total_changes - before
    duplicates = len(rows) - inserted  # already in the database
    conn.execute(
        "INSERT INTO ingestion_log(source, run_at, read, inserted, duplicates, rejected) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            Path(path).name,
            datetime.now().isoformat(timespec="seconds"),
            n_read,
            inserted,
            duplicates,
            sum(rejected.values()),
        ),
    )
    conn.commit()
    return {
        "file": Path(path).name,
        "rows_read": n_read,
        "inserted": inserted,
        "already_present": duplicates,
        "rejected": rejected,
        "categorized_by": df["category_source"].value_counts().to_dict(),
        "period": f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}" if len(df) else None,
    }


def add_transaction(
    conn: sqlite3.Connection,
    date: str,
    amount: float,
    category: str,
    description: str = "",
    channel: str = "manual",
) -> dict:
    """Insert a single transaction typed, spoken or photographed by the user."""
    df = pd.DataFrame(
        [
            {
                "date": date,
                "amount": str(amount),
                "description": description,
                "category": category,
                "merchant_id": None,
                "city": None,
                "state": None,
                "mcc": None,
                "channel": channel,
                "errors": None,
                "external_id": None,
            }
        ]
    )
    df, rejected = validate(normalize(df))
    if rejected:
        return {
            "ok": False,
            "error": f"Invalid transaction ({list(rejected)}): use date YYYY-MM-DD and a non-zero amount.",
        }
    df = categorize(df)
    r = df.iloc[0]
    amount_c = cents(r["amount"])
    h = hashlib.sha1(
        f"{channel}|{r['date']:%Y-%m-%d %H:%M}|{amount_c}|{r['description']}".encode()
    ).hexdigest()
    cur = conn.execute(
        """INSERT OR IGNORE INTO transactions
        (date, amount_cents, category, description, channel, source, hash) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            r["date"].strftime("%Y-%m-%d %H:%M:%S"),
            amount_c,
            r["category"],
            r["description"],
            channel,
            channel,
            h,
        ),
    )
    conn.commit()
    if cur.rowcount == 0:
        return {"ok": False, "error": "This transaction is already registered."}
    return {
        "ok": True,
        "id": cur.lastrowid,
        "date": f"{r['date']:%Y-%m-%d}",
        "amount": round(float(r["amount"]), 2),
        "category": r["category"],
    }

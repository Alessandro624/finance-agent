"""Turn the raw Kaggle dataset into per-user bank exports, the input of the ingestion pipeline.

For every selected client it writes:
    data/statements/user_<id>.csv   5 years of transactions in the bank's own (raw) format:
                                    '$' amounts, failed transactions with their error, refunds.
                                    Card numbers, CVV, client id and zip are NOT exported.
    data/statements/profiles.json   income, debt, credit score, age and segment of each user

Protagonist 4 is also exported as JSON, to exercise the multi-format loader.

Usage (from the finance-agent folder):
    python scripts/export_statements.py                        # the 5 protagonists
    python scripts/export_statements.py --clients 12 34 56     # specific clients
    python scripts/export_statements.py --per-segment 4 --split test   # evaluation sample
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

START, END = "2014-11-01", "2019-10-31 23:59:59"
EXPORT_COLS = [
    "id",
    "date",
    "amount",
    "merchant_id",
    "merchant_city",
    "merchant_state",
    "mcc",
    "use_chip",
    "errors",
]
JSON_CLIENTS = {4}


def select_clients(args) -> list[int]:
    """Select accounts for the requested split using the prepared segment assignments."""
    seg = pd.read_csv(config.PROCESSED / "segments.csv")
    if args.clients:
        return args.clients
    if args.per_segment:
        pool = seg[(seg["split"] == args.split) & ~seg["protagonist"]]
        return (
            pool.groupby("segment")
            .sample(n=args.per_segment, random_state=42)["client_id"]
            .astype(int)
            .tolist()
        )
    return seg.loc[seg["protagonist"], "client_id"].astype(int).tolist()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--clients", type=int, nargs="*")
    parser.add_argument("--per-segment", type=int)
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    args = parser.parse_args()
    clients = select_clients(args)
    config.STATEMENTS.mkdir(parents=True, exist_ok=True)
    print("exporting clients:", clients)

    keep = []
    for chunk in pd.read_csv(
        config.RAW / "transactions_data.csv", chunksize=2_000_000, dtype={"errors": str}
    ):
        chunk = chunk[chunk["client_id"].isin(clients) & chunk["date"].between(START, END)]
        keep.append(chunk)
    tx = pd.concat(keep)

    for cid, rows in tx.groupby("client_id"):
        rows = rows.sort_values("date")[EXPORT_COLS]
        rows.to_csv(config.STATEMENTS / f"user_{cid}.csv", index=False)
        if cid in JSON_CLIENTS:
            rows.to_json(config.STATEMENTS / f"user_{cid}.json", orient="records", indent=1)
        print(f"  user_{cid}: {len(rows)} rows")

    users = pd.read_csv(config.RAW / "users_data.csv").set_index("id")
    seg = pd.read_csv(config.PROCESSED / "segments.csv").set_index("client_id")
    prof_path = config.STATEMENTS / "profiles.json"
    profiles = json.loads(prof_path.read_text()) if prof_path.exists() else {}
    for cid in clients:
        u = users.loc[cid]
        profiles[str(cid)] = {
            "yearly_income": float(u["yearly_income"].lstrip("$")),
            "total_debt": float(u["total_debt"].lstrip("$")),
            "credit_score": int(u["credit_score"]),
            "age": int(u["current_age"]),
            "gender": u["gender"],
            "segment": int(seg.loc[cid, "segment"]),
            "segment_name": seg.loc[cid, "segment_name"],
            "split": seg.loc[cid, "split"],
        }
    prof_path.write_text(json.dumps(profiles, indent=2))
    print("profiles ->", prof_path)


if __name__ == "__main__":
    main()

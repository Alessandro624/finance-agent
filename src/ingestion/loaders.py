"""Step 1 of the ingestion pipeline: read a CSV / JSON bank export and map its columns
onto the common schema, whatever the bank calls them."""

import csv
import json
from pathlib import Path

import pandas as pd

# common field -> accepted column names (lower case) in the input files
COLUMN_ALIASES = {
    "date": ["date", "transaction_date", "booking_date", "data", "timestamp"],
    "amount": ["amount", "value", "importo", "transaction_amount", "amt"],
    "description": ["description", "merchant", "merchant_name", "memo", "note", "descrizione", "details"],
    "category": ["category", "categoria"],
    "merchant_id": ["merchant_id"],
    "city": ["merchant_city", "city"],
    "state": ["merchant_state", "state"],
    "mcc": ["mcc", "merchant_category_code"],
    "channel": ["use_chip", "channel", "method", "payment_method"],
    "errors": ["errors", "error", "status_error"],
    "external_id": ["id", "transaction_id", "tx_id"],
}
REQUIRED = ["date", "amount"]


class IngestionError(ValueError):
    """Raised with a message that tells the caller (or the LLM) how to fix the input."""


def read_file(path: str | Path) -> pd.DataFrame:
    """Read CSV or JSON into a table before validating individual transactions."""
    path = Path(path)
    if not path.exists():
        raise IngestionError(f"File '{path}' not found. Check the path or list the files in data/statements.")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            sep = csv.Sniffer().sniff(f.read(4096), delimiters=",;\t|").delimiter
        df = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig")
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):  # {"transactions": [...]} or similar wrapper
            data = next((v for v in data.values() if isinstance(v, list)), None)
        if not isinstance(data, list):
            raise IngestionError("JSON must be a list of transactions or an object containing one.")
        df = pd.DataFrame(data).astype(str)
    else:
        raise IngestionError(f"Unsupported format '{suffix}'. Supported: .csv, .json")
    return map_columns(df)


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve bank-specific column aliases. Date and amount are required."""
    lower = {c.lower().strip(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for field, aliases in COLUMN_ALIASES.items():
        src = next((lower[a] for a in aliases if a in lower), None)
        out[field] = df[src] if src is not None else None
    missing = [f for f in REQUIRED if out[f].isna().all()]
    if missing:
        raise IngestionError(
            f"Missing required column(s) {missing}. Found columns: {list(df.columns)}. "
            f"Accepted names: { {f: COLUMN_ALIASES[f] for f in missing} }"
        )
    return out.replace({"nan": None, "None": None, "": None})

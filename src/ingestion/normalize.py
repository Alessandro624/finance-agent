"""Step 2: normalize values (amounts, dates, channels) into a single representation."""

import re

import pandas as pd

_CURRENCY = re.compile(r"[^\d,.\-+]")  # drop $, €, spaces, letters


def parse_amount(raw) -> float | None:
    """'$-77.00' -> -77.0, '1.234,56 €' -> 1234.56, '1,234.56' -> 1234.56. None if unparsable."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = _CURRENCY.sub("", str(raw))
    if not s or s in "+-":
        return None
    if "," in s and "." in s:  # the last separator is the decimal one
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:  # '12,50' decimal comma / '1,234' thousands
        head, _, tail = s.rpartition(",")
        s = f"{head.replace(',', '')}.{tail}" if len(tail) != 3 else s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_dates(col: pd.Series) -> pd.Series:
    """ISO dates first; anything left is retried as day-first (European) format."""
    iso = pd.to_datetime(col, errors="coerce", format="ISO8601")
    rest = iso.isna() & col.notna()
    if rest.any():
        iso[rest] = pd.to_datetime(col[rest], errors="coerce", dayfirst=True, format="mixed")
    return iso


CHANNELS = {"swipe transaction": "swipe", "chip transaction": "chip", "online transaction": "online"}


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["amount"] = out["amount"].map(parse_amount)
    out["date"] = parse_dates(out["date"])
    out["channel"] = out["channel"].map(lambda c: CHANNELS.get(str(c).lower(), c) if c else None)
    out["mcc"] = pd.to_numeric(out["mcc"], errors="coerce").astype("Int64")
    out["description"] = out["description"].map(lambda d: " ".join(str(d).split())[:200] if d else None)
    return out

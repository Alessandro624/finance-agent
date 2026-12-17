"""Step 4: assign a spending category to every transaction.

Symbolic first, neural last:
  1. a valid category already present in the file is kept;
  2. the MCC code is mapped with the official table (data/mcc_categories.json);
  3. keyword rules on the description;
  4. only what is still unknown goes to an optional LLM fallback (constrained to the category list),
     otherwise it becomes 'other'.
"""

import json
from collections.abc import Callable

import pandas as pd

from src import config

_spec = json.loads(config.MCC_CATEGORIES.read_text(encoding="utf-8"))
MCC_TO_CATEGORY = {code: cat for cat, codes in _spec["categories"].items() for code in codes}
MCC_LABELS = (
    {int(k): v for k, v in json.loads((config.RAW / "mcc_codes.json").read_text(encoding="utf-8")).items()}
    if (config.RAW / "mcc_codes.json").exists()
    else {}
)

KEYWORDS = {  # lower-case substrings of the description -> category (English + Italian)
    "groceries": ["grocery", "supermarket", "market", "spesa", "supermercato", "alimentari"],
    "dining": ["restaurant", "pizza", "bar", "cafe", "coffee", "ristorante", "pizzeria", "caffè"],
    "transport": [
        "fuel",
        "gas station",
        "taxi",
        "uber",
        "train",
        "bus",
        "toll",
        "benzina",
        "treno",
        "autobus",
    ],
    "bills_utilities": ["electric", "water bill", "internet", "phone", "bolletta", "luce", "gas bill"],
    "health_personal_care": ["pharmacy", "doctor", "dentist", "farmacia", "medico", "barber", "parrucchiere"],
    "shopping": ["amazon", "clothes", "shoes", "electronics", "vestiti", "scarpe"],
    "entertainment": ["cinema", "movie", "concert", "netflix", "spotify", "teatro"],
    "travel": ["hotel", "flight", "airline", "volo", "albergo"],
    "home": ["furniture", "ikea", "hardware", "mobili"],
    "money_transfer": ["transfer", "bonifico", "wire"],
}


def by_keywords(description: str | None) -> str | None:
    if not description:
        return None
    d = description.lower()
    return next((cat for cat, words in KEYWORDS.items() if any(w in d for w in words)), None)


def categorize(df: pd.DataFrame, llm_fallback: Callable[[str], str] | None = None) -> pd.DataFrame:
    """Prefer valid file labels, then MCC and keywords. Record the source of each decision."""
    out = df.copy()
    given = out["category"].where(out["category"].isin(config.CATEGORIES)).astype(object)
    from_mcc = out["mcc"].map(lambda m: MCC_TO_CATEGORY.get(int(m)) if pd.notna(m) else None).astype(object)
    from_kw = out["description"].map(by_keywords).astype(object)
    out["category"] = given.fillna(from_mcc).fillna(from_kw)
    out["category_source"] = (
        given.notna()
        .map({True: "file"})
        .fillna(from_mcc.notna().map({True: "mcc"}))
        .fillna(from_kw.notna().map({True: "keywords"}))
    )

    unknown = out["category"].isna()
    if llm_fallback is not None and unknown.any():
        guesses = out.loc[unknown, "description"].map(lambda d: llm_fallback(d or ""))
        valid = guesses.where(guesses.isin(config.CATEGORIES))
        out.loc[unknown, "category"] = valid
        out.loc[unknown & out["category"].notna(), "category_source"] = "llm"
    out["category"] = out["category"].fillna("other")
    out["category_source"] = out["category_source"].fillna("default")
    # bank exports without a description: use the merchant type, so that text search works
    mcc_label = out["mcc"].map(lambda m: MCC_LABELS.get(int(m)) if pd.notna(m) else None)
    out["description"] = out["description"].fillna(mcc_label)
    return out

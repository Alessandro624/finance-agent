"""Client segmentation for the Personal Finance Manager.

Uses ALL eligible clients of the Kaggle dataset (computingvictor/transactions-fraud-datasets)
without training the LLM:

1. builds one feature vector per client over the last 5 years (Nov 2014 - Oct 2019);
2. groups clients into spending profiles with k-means (k chosen by silhouette score);
3. stores per-segment medians, used by the agent for peer comparison and "like your peers" budgets;
4. splits clients into dev / test (stratified by segment) for the evaluation;
5. picks one representative "protagonist" client per segment for the demo.

Usage (from the finance-agent folder):
    python scripts/segment_clients.py            # full run, k chosen automatically
    python scripts/segment_clients.py --k 6      # force the number of segments

Outputs (data/processed/):
    client_features.csv   one row per client, raw (interpretable) features
    k_selection.csv       silhouette score for every k tried
    segments.csv          client_id, segment, split, protagonist flag
    segment_profiles.csv  per-segment medians (the "peer" reference)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

START, END = "2014-11-01", "2019-10-31 23:59:59"
N_MONTHS = 60
MIN_INCOME = 15_000  # yearly $, drops clients with placeholder incomes (e.g. $1)
MIN_TX = 2_000  # successful purchases in 5 years, to have a usable history
SEED = 42
TEST_FRACTION = 0.3


def money(col: pd.Series) -> pd.Series:
    """'$-77.00' -> -77.0"""
    return col.str.replace("$", "", regex=False).astype(float)


def load_category_map() -> tuple[dict[int, str], list[str]]:
    spec = json.loads((ROOT / "data" / "mcc_categories.json").read_text(encoding="utf-8"))
    mapping = {code: cat for cat, codes in spec["categories"].items() for code in codes}
    return mapping, list(spec["categories"]) + [spec["default"]]


def build_features() -> pd.DataFrame:
    """One row per client: income, debt, spending level and spending mix over 5 years."""
    users = pd.read_csv(RAW / "users_data.csv")
    for c in ["yearly_income", "total_debt"]:
        users[c] = money(users[c])
    users = users.set_index("id")[["current_age", "gender", "yearly_income", "total_debt", "credit_score"]]

    tx = pd.read_csv(
        RAW / "transactions_data.csv", usecols=["date", "client_id", "amount", "mcc", "errors", "use_chip"]
    )
    tx["date"] = pd.to_datetime(tx["date"])
    first_seen = tx.groupby("client_id")["date"].min()
    tx = tx[(tx["date"] >= START) & (tx["date"] <= END) & tx["errors"].isna()]  # only successful tx
    tx["amount"] = money(tx["amount"])
    purchases = tx[tx["amount"] > 0].copy()  # refunds excluded

    cat_map, categories = load_category_map()
    purchases["category"] = purchases["mcc"].map(cat_map).fillna("other")

    g = purchases.groupby("client_id")
    feats = pd.DataFrame(
        {
            "n_tx": g.size(),
            "spend_month": g["amount"].sum() / N_MONTHS,
            "avg_ticket": g["amount"].mean(),
            "online_pct": g["use_chip"].apply(lambda s: (s == "Online Transaction").mean()),
            "n_refunds": tx[tx["amount"] < 0].groupby("client_id").size(),
        }
    ).fillna({"n_refunds": 0})

    shares = purchases.pivot_table(
        index="client_id", columns="category", values="amount", aggfunc="sum", fill_value=0
    )
    shares = shares.reindex(columns=categories, fill_value=0)
    shares = shares.div(shares.sum(axis=1), axis=0).add_prefix("share_")

    feats = feats.join(shares).join(users, how="inner")
    feats["income_month"] = feats["yearly_income"] / 12
    feats["spend_ratio"] = feats["spend_month"] / feats["income_month"]
    feats["debt_ratio"] = feats["total_debt"] / feats["yearly_income"]
    feats["full_5y"] = first_seen.reindex(feats.index) <= pd.Timestamp(START) + pd.Timedelta(days=30)

    eligible = feats["full_5y"] & (feats["yearly_income"] >= MIN_INCOME) & (feats["n_tx"] >= MIN_TX)
    print(f"clients with transactions: {len(feats)}, eligible: {eligible.sum()}")
    return feats[eligible].drop(columns="full_5y")


def model_matrix(feats: pd.DataFrame) -> np.ndarray:
    """Features used by k-means: log-scaled ratios + spending mix, standardized."""
    X = pd.DataFrame(
        {
            "log_spend_ratio": np.log(feats["spend_ratio"]),
            "log_debt_ratio": np.log1p(feats["debt_ratio"]),
            "credit_score": feats["credit_score"],
            "age": feats["current_age"],
            "online_pct": feats["online_pct"],
            "log_avg_ticket": np.log(feats["avg_ticket"]),
        }
    )
    X = X.join(feats.filter(like="share_"))
    return StandardScaler().fit_transform(X)


def choose_k(X: np.ndarray, k_range=range(4, 9)) -> tuple[int, pd.DataFrame]:
    rows = []
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)
        rows.append({"k": k, "silhouette": silhouette_score(X, labels, random_state=SEED)})
    scores = pd.DataFrame(rows)
    print(scores.round(3).to_string(index=False))
    return int(scores.loc[scores["silhouette"].idxmax(), "k"]), scores


def name_segment(p: pd.Series) -> str:
    """Readable name from the segment medians, with explicit (symbolic) rules checked in order."""
    if p["share_money_transfer"] > 0.30:
        return "transfer_heavy"  # most of the spending is money transfers
    if p["share_transport"] > 0.30 and p["online_pct"] > 0.25:
        return "commuter_online"  # car / transport costs + many online purchases
    if p["share_dining"] > 0.20:
        return "dining_out"  # restaurants and bars dominate
    if p["spend_ratio"] < 1.0:
        return "balanced"  # spends less than it earns
    if p["share_groceries"] + p["share_health_personal_care"] > 0.30:
        return "household"  # groceries, pharmacy, everyday needs
    return f"segment_{p.name}"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--k", type=int, help="number of segments (default: best silhouette in 4..8)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    feats = build_features()
    feats.round(4).to_csv(OUT / "client_features.csv", index_label="client_id")

    X = model_matrix(feats)
    best_k, scores = choose_k(X)
    scores.to_csv(OUT / "k_selection.csv", index=False)
    k = args.k or best_k
    print(f"using k = {k}")

    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
    seg = pd.DataFrame({"segment": km.labels_}, index=feats.index)

    # protagonist = client closest to its segment centroid (the most "typical" member)
    dist = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    seg["dist_to_centroid"] = dist
    protagonists = seg.groupby("segment")["dist_to_centroid"].idxmin()
    seg["protagonist"] = seg.index.isin(protagonists.values)

    # dev / test split stratified by segment; protagonists always in dev (used for the demo)
    rng = np.random.default_rng(SEED)
    seg["split"] = "dev"
    for _, members in seg[~seg["protagonist"]].groupby("segment"):
        test_ids = rng.choice(members.index, size=round(len(members) * TEST_FRACTION), replace=False)
        seg.loc[test_ids, "split"] = "test"

    profile_cols = [
        "income_month",
        "spend_month",
        "spend_ratio",
        "debt_ratio",
        "credit_score",
        "current_age",
        "online_pct",
        "avg_ticket",
    ] + list(feats.filter(like="share_").columns)
    profiles = feats[profile_cols].join(seg["segment"]).groupby("segment").median()
    profiles.insert(0, "n_clients", seg.groupby("segment").size())
    profiles.insert(0, "name", profiles.apply(name_segment, axis=1))
    profiles.round(4).to_csv(OUT / "segment_profiles.csv")

    seg.insert(1, "segment_name", seg["segment"].map(profiles["name"]))
    seg.round(4).to_csv(OUT / "segments.csv", index_label="client_id")

    pd.set_option("display.width", 250)
    print("\nsegment profiles (medians):")
    print(profiles.round(2).T.to_string())
    print("\nsplit:", seg.groupby(["segment", "split"]).size().unstack().to_string())
    print("\nprotagonists:", protagonists.to_dict())


if __name__ == "__main__":
    main()

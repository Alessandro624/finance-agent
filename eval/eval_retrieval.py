"""Retrieval evaluation on the knowledge base, BEFORE connecting it to the agent (Lab02 Part 2).

For every configuration (chunking x chunk size x retriever) computes, on data/eval/kb_questions.json:
    Recall@k  fraction of questions whose gold section is in the top k (k = 1, 3, 5)
    MRR       mean of 1 / rank of the first chunk covering the gold section (rank <= 10)
separately for semantic, keyword (codes, numbers, %) and Italian questions.

Usage (from the finance-agent folder):  python eval/eval_retrieval.py
Output: eval/results/retrieval.csv
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval.index import KBIndex  # noqa: E402

CONFIGS = [("heading", None)] + [(s, size) for s in ("fixed", "overlap") for size in (40, 80, 150)]
RETRIEVERS = ["dense", "sparse", "hybrid"]
KS = [1, 3, 5]


def evaluate(index: KBIndex, questions: list[dict]) -> list[dict]:
    rows = []
    for q in questions:
        ranked = index.retriever.rank(q["question"], 10)
        rank = next((pos + 1 for pos, (i, _) in enumerate(ranked) if index.chunks[i].covers(q["gold"])), None)
        rows.append(
            {
                "id": q["id"],
                "kind": q["kind"],
                "rank": rank,
                **{f"recall@{k}": int(rank is not None and rank <= k) for k in KS},
                "rr": 1 / rank if rank else 0.0,
            }
        )
    return rows


def main():
    questions = json.loads((ROOT / "data" / "eval" / "kb_questions.json").read_text(encoding="utf-8"))
    results = []
    for strategy, size in CONFIGS:
        for retriever in RETRIEVERS:
            index = KBIndex(
                ROOT / "data" / "kb",
                strategy=strategy,
                size=size or 80,
                overlap=(size or 80) // 4,
                retriever=retriever,
            )
            for r in evaluate(index, questions):
                results.append(
                    {
                        "chunking": strategy,
                        "size": size or "section",
                        "retriever": retriever,
                        "n_chunks": len(index.chunks),
                        **r,
                    }
                )
    df = pd.DataFrame(results)
    out = Path(os.environ.get("FINANCE_RESULTS", ROOT / "eval" / "results"))
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "retrieval.csv", index=False)

    metrics = ["recall@1", "recall@3", "recall@5", "rr"]
    summary = df.groupby(["chunking", "size", "retriever"])[metrics].mean().rename(columns={"rr": "MRR"})
    pd.set_option("display.width", 200)
    print(summary.round(3).sort_values("MRR", ascending=False).to_string())
    best = summary["MRR"].idxmax()
    print("\nbest configuration:", best)
    print("\nbest configuration by kind of question:")
    sel = df[(df.chunking == best[0]) & (df["size"] == best[1])]
    print(
        sel.groupby(["retriever", "kind"])[metrics].mean().rename(columns={"rr": "MRR"}).round(3).to_string()
    )
    summary.round(4).to_csv(out / "retrieval_summary.csv")


if __name__ == "__main__":
    main()

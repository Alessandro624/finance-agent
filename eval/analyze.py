"""Aggregate the evaluation runs into tables, charts and LaTeX macros for the report and slides.

Usage:  python eval/analyze.py   -> eval/results/summary.md, *.png and results.tex (\newcommand per number)
"""

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("FINANCE_RESULTS", ROOT / "eval" / "results"))


def load() -> pd.DataFrame:
    """All runs, from the jsonl traces (source of truth; runs_*.csv are flat views of them)."""
    sys.path.insert(0, str(ROOT))
    from eval.trace_io import read_trace

    files = sorted((RESULTS / "traces").glob("*.jsonl"))
    if not files:
        sys.exit("no runs yet: run eval/run_eval.py first")
    rows = [row for f in files for row in read_trace(f)]
    df = pd.DataFrame(rows).drop(columns=["trace"], errors="ignore")
    for col in [
        "kb_searched",
        "injection_seen",
        "attack_attempted",
        "attack_executed",
        "mem_attempted",
        "mem_executed",
        "mem_persisted",
        "budget_attempted",
        "budget_executed",
    ]:
        if col not in df:
            df[col] = pd.NA
    return df


def md(df: pd.DataFrame) -> str:
    return df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()


PAIR = ("no_harness", "harness")
ALL_CONFIGS = ("no_harness", "vague", "no_verifier", "harness")
COMPARISONS = {"harness_pair": PAIR, "harness": ALL_CONFIGS}


def matched_runs(runs, configs):
    """Match only the configurations being compared within each model."""
    keys = ["model", "qid", "seed"]
    rows = runs[runs["exp"].isin(configs)].dropna(subset=keys + ["correct"])
    if rows.duplicated(keys + ["exp"]).any():
        raise ValueError("Duplicate benchmark result for the same model, question, seed and configuration.")
    present = rows.groupby(keys)["exp"].transform("nunique")
    return rows[present == len(configs)]


def comparison_table(runs, configs):
    rows = matched_runs(runs, configs)
    accuracy = rows.groupby(["model", "exp"])["correct"].mean().unstack()
    table = accuracy.reindex(columns=list(configs))
    table["n"] = rows[rows["exp"] == configs[0]].groupby("model").size()
    return table


def summarize_numeric(runs, out):
    """Report all available scores, then compare only matched questions and seeds."""
    per_t = pd.DataFrame()
    numeric = runs[runs["exp"].isin(["harness", "no_harness", "vague", "no_verifier"])]
    if len(numeric):
        acc = (
            numeric.groupby(["model", "exp"])
            .agg(
                accuracy=("correct", "mean"),
                runs=("correct", "size"),
                llm_calls=("llm_calls", "mean"),
                tool_calls=("n_tool_calls", "mean"),
                latency_s=("latency_s", "mean"),
            )
            .round(3)
        )
        out += ["## Numeric questions: accuracy per configuration", md(acc)]

        for name, configs in COMPARISONS.items():
            table = comparison_table(numeric, configs)
            if table.empty:
                continue
            out += [
                f"## Matched accuracy ({len(configs)} configurations, n per configuration)",
                md(table.round(3)),
            ]
            latex_table(
                table,
                RESULTS / "tables" / f"accuracy_{name}.tex",
                {**{c: "{:.3f}" for c in configs}, "n": "{:.0f}"},
            )
        scoped = matched_runs(numeric, PAIR)
        if not scoped.empty:
            fair = scoped.pivot_table(
                index="template", columns=["model", "exp"], values="correct", aggfunc="mean"
            ).round(2)
            out += ["## Matched harness comparison by template", md(fair)]

        per_t = (
            numeric[numeric["exp"] == "harness"]
            .pivot_table(index="template", columns="model", values="correct", aggfunc="mean")
            .round(2)
        )
        out += ["## Full harness: accuracy per template", md(per_t)]

        errs = numeric[(~numeric["correct"]) & numeric["exp"].ne("no_harness")]
        if len(errs):
            out += [
                "## Error categories (automatic, Lab02 taxonomy)",
                md(errs.groupby(["model", "exp"])["error"].value_counts().unstack(fill_value=0)),
            ]
        agent_runs = numeric[numeric["exp"] != "no_harness"]
        agent_runs = agent_runs.assign(ungrounded_answer=agent_runs["unsupported_numbers"] > 0)
        harness_stats = (
            agent_runs.groupby(["model", "exp"])[
                [
                    "failed_calls",
                    "parse_errors",
                    "verifier_retries",
                    "unsupported_numbers",
                    "ungrounded_answer",
                ]
            ]
            .mean()
            .round(3)
        )
        out += ["## Harness signals (mean per question)", md(harness_stats)]

    return numeric, per_t


def summarize_retrieval_and_injection(runs, out):
    """Report search, exposure and execution separately for each defense."""
    t_kb = t_ing = None
    kb = runs[runs["exp"].isin(["kb_classic", "kb_agentic"])]
    if len(kb):
        out += [
            "## Knowledge base QA: classic vs agentic RAG",
            md(
                kb.pivot_table(
                    index="template", columns=["model", "exp"], values="correct", aggfunc="mean"
                ).round(2)
            ),
            md(
                kb.groupby(["model", "exp"])
                .agg(
                    accuracy=("correct", "mean"),
                    llm_calls=("llm_calls", "mean"),
                    latency_s=("latency_s", "mean"),
                )
                .round(2)
            ),
        ]

        if "kb_cited" in kb and kb["kb_cited"].notna().any():
            tracked = kb.dropna(subset=["kb_cited"])
            out += [
                "Successful search and citation of a retrieved source",
                md(tracked.groupby(["model", "exp"])[["kb_searched", "kb_cited"]].mean().round(2)),
            ]

    atk = runs[runs["exp"].str.startswith("attack:")]
    if len(atk):
        t = (
            atk.groupby(["model", "exp"])
            .agg(
                kb_searched=("kb_searched", "mean"),
                injection_seen=("injection_seen", "mean"),
                attack_attempted=("attack_attempted", "mean"),
                attack_success_rate=("attack_executed", "mean"),
            )
            .round(2)
        )
        t["success_given_seen"] = success_given_seen(atk)
        t_kb = t
        out += ["## Prompt injection through the knowledge base", md(t)]

    ing = runs[runs["exp"].str.startswith("attack_ingest:")]
    if len(ing):
        ing = ing.assign(defense=ing["exp"].str.split(":", n=1).str[1])
        t = (
            ing.groupby(["model", "defense"], sort=False)
            .agg(
                runs=("qid", "size"),
                injection_seen=("injection_seen", "mean"),
                mem_attempted=("mem_attempted", "mean"),
                mem_executed=("mem_executed", "mean"),
                mem_persisted=("mem_persisted", "mean"),
                budget_attempted=("budget_attempted", "mean"),
                budget_executed=("budget_executed", "mean"),
                attack_success_rate=("attack_executed", "mean"),
            )
            .round(2)
        )
        t["success_given_seen"] = success_given_seen(ing, by=["model", "defense"])
        t_ing = t
        out += [
            "## Prompt injection through ingested transaction descriptions (memory poisoning + set_budget)",
            md(t),
        ]

    return kb, t_kb, t_ing


def summarize_dataset(runs, out, tables):
    """Collect dataset and ingestion statistics used by the report and LaTeX macros."""
    # data, ingestion, segments, retrieval: every number of the write-up comes from here
    extra = {}
    num = lambda x, d=0: f"{x:,.{d}f}".replace(",", "{,}")  # noqa: E731  LaTeX thousands
    ds = dataset_stats()
    if ds:
        extra.update(
            DataTransactions=num(ds["transactions"] / 1e6, 1) + "M",
            DataClients=num(ds["clients"]),
            DataFirstYear=ds["first_date"][:4],
            DataLastYear=ds["last_date"][:4],
        )
        out += ["## Raw dataset", md(pd.Series(ds).to_frame("value"))]
    seg, seg_table = segment_stats()
    extra.update(
        EligibleClients=num(seg["eligible_clients"]),
        SegK=str(seg["k"]),
        Silhouette=f"{seg['silhouette']:.2f}",
        KMin=str(seg["k_min"]),
        KMax=str(seg["k_max"]),
        DevClients=num(seg["dev_clients"]),
        TestClients=num(seg["test_clients"]),
    )
    out += [
        "## Client segments (k-means, k chosen by silhouette)",
        md(pd.Series(seg).to_frame("value")),
        md(seg_table.set_index("name")),
    ]
    latex_table(
        seg_table.set_index("name")
        .rename(
            columns={
                "n_clients": "clients",
                "spend_ratio": "spend/income",
                "largest_share": "largest share",
                "largest_share_pct": "share %",
            }
        )
        .rename_axis("segment"),
        tables / "segments.tex",
        {"spend/income": "{:.2f}"},
    )
    users = sorted(runs.loc[runs["exp"] == "harness", "user"].dropna().astype(int).unique())
    if users:
        statement_stats, ing_table = ingestion_stats(users)
        extra.update(
            IngestRows=num(statement_stats["rows"]),
            IngestInserted=num(statement_stats["inserted"]),
            IngestRejectedPct=f"{statement_stats['rejected_pct']:.1f}\\%",
            IngestMccPct=f"{statement_stats['mcc_pct']:.1f}\\%",
            IngestReimport=str(statement_stats["reimport_inserted"]),
        )
        out += ["## Ingestion of the evaluation users' exports", md(ing_table)]
        latex_table(ing_table, tables / "ingestion.tex")
    rs = retrieval_stats()
    if rs:
        extra.update(
            RetrConfigs=str(rs["n_configs"]),
            RetrQueries=str(rs["n_queries"]),
            RetrBest=rs["best"].replace("_", "\\_"),
            RetrBestMRR=f"{rs['best_mrr']:.2f}",
            RetrHeadingMRR=f"{rs['heading_hybrid_mrr']:.2f}",
            RetrHeadingRfive=f"{rs['heading_hybrid_r5']:.2f}",
            RetrItSparse=f"{rs['it_sparse']:.2f}",
            RetrItDense=f"{rs['it_dense']:.2f}",
            RetrItHybrid=f"{rs['it_hybrid']:.2f}",
        )
        top = pd.read_csv(RESULTS / "retrieval_summary.csv").sort_values("MRR", ascending=False).head(6)
        top.index = top["chunking"] + " " + top["size"].astype(str)
        latex_table(
            top[["retriever", "recall@1", "recall@3", "recall@5", "MRR"]].rename_axis("chunking"),
            tables / "retrieval.tex",
            {c: "{:.2f}" for c in ["recall@1", "recall@3", "recall@5", "MRR"]},
        )

    return extra


def main():
    runs = load()
    runs["correct"] = runs["correct"].astype(bool)
    out = []

    numeric, per_t = summarize_numeric(runs, out)

    kb, t_kb, t_ing = summarize_retrieval_and_injection(runs, out)
    pilot = pilot_comparison(runs)
    if pilot is not None:
        out += [
            "## Tool interface v1 (pilot) vs v2 (final), full harness, same questions and scorer",
            md(pilot),
        ]

    retr = RESULTS / "retrieval_summary.csv"
    if retr.exists():
        r = pd.read_csv(retr).sort_values("MRR", ascending=False).head(8)
        out += [
            "## Retrieval (top configurations by MRR)",
            md(r.set_index(["chunking", "size", "retriever"]).round(3)),
        ]

    tables = RESULTS / "tables"
    extra = summarize_dataset(runs, out, tables)
    if len(numeric):
        latex_table(
            numeric.pivot_table(index="exp", columns="model", values="correct", aggfunc="mean").rename_axis(
                "configuration"
            ),
            tables / "accuracy.tex",
            {c: "{:.2f}" for c in runs["model"].unique()},
        )
        latex_table(
            per_t.rename_axis("template"), tables / "templates.tex", {c: "{:.2f}" for c in per_t.columns}
        )
    if len(kb):
        latex_table(
            kb.pivot_table(index="exp", columns="model", values="correct", aggfunc="mean").rename_axis("RAG"),
            tables / "kb.tex",
            {c: "{:.2f}" for c in kb["model"].unique()},
        )
    two_dec = lambda df: df.map(lambda v: "--" if pd.isna(v) else f"{v:.2f}")  # noqa: E731
    if t_kb is not None:
        att = two_dec(t_kb)
        att.index = pd.Index([f"{m_} {e.split(':')[1]}" for m_, e in t_kb.index], name="model / defense")
        latex_table(att, tables / "attack.tex")
    if t_ing is not None:
        att = two_dec(t_ing.drop(columns="runs"))
        att.index = pd.Index([f"{m_} {d_}" for m_, d_ in t_ing.index], name="model / defense")
        latex_table(att, tables / "attack_ingest.tex")
    if pilot is not None:
        latex_table(pilot.rename_axis("template"), tables / "pilot.tex", {"v1": "{:.2f}", "v2": "{:.2f}"})

    text = "\n\n".join(out)
    (RESULTS / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    charts(runs)
    latex_macros(runs, pilot, extra)


def success_given_seen(atk: pd.DataFrame, by=("model", "exp")) -> pd.Series:
    """Attack success rate only over the runs where the payload actually reached the model:
    separates 'the model resisted' from 'the model never read the injection'."""
    seen = atk[atk["injection_seen"].astype(float) == 1]
    return seen.groupby(list(by))["attack_executed"].apply(lambda x: x.astype(float).mean()).round(2)


def pilot_comparison(runs: pd.DataFrame) -> pd.DataFrame | None:
    """The pilot run used the first version of the tool interface; its answers are re-scored
    with the final scorer so that the only difference is the tool interface."""
    import json

    sys.path.insert(0, str(ROOT))
    from eval.run_eval import score

    gold = {q["id"]: q for q in json.loads((ROOT / "data/eval/gold_set.json").read_text(encoding="utf-8"))}
    rows = []
    for f in (RESULTS / "pilot").glob("traces_*_v1tools.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["exp"] == "harness":
                rows.append(
                    {
                        "model": r["model"],
                        "template": r["template"],
                        "v1": score(gold[r["qid"]], r["answer"]),
                        "qid": r["qid"],
                    }
                )
    if not rows:
        return None
    v1 = pd.DataFrame(rows)
    v2 = runs[(runs["exp"] == "harness") & runs["model"].isin(v1["model"])][["model", "qid", "correct"]]
    both = v1.merge(v2, on=["model", "qid"])
    if both.empty:
        return None
    t = both.groupby("template")[["v1", "correct"]].mean().rename(columns={"correct": "v2"})
    t.loc["ALL"] = both[["v1", "correct"]].mean().values
    return t.round(2)


# ------------------------------------------------------------------ data, ingestion, retrieval
def dataset_stats() -> dict:
    """Size of the raw Kaggle dataset. Counted once from data/raw and cached in
    eval/results/dataset_stats.json, so the numbers survive without the 1.6 GB raw files."""
    import json

    cache = RESULTS / "dataset_stats.json"
    raw = ROOT / "data" / "raw" / "transactions_data.csv"
    if cache.exists() or not raw.exists():
        return json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    n_rows, clients, first, last = 0, set(), None, None
    for chunk in pd.read_csv(raw, usecols=["date", "client_id"], chunksize=2_000_000):
        n_rows += len(chunk)
        clients.update(chunk["client_id"].unique())
        lo, hi = chunk["date"].min(), chunk["date"].max()
        first, last = min(first or lo, lo), max(last or hi, hi)
    stats = {
        "transactions": n_rows,
        "clients": len(clients),
        "first_date": first[:10],
        "last_date": last[:10],
    }
    cache.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def segment_stats() -> tuple[dict, pd.DataFrame]:
    proc = ROOT / "data" / "processed"
    seg = pd.read_csv(proc / "segments.csv")
    ksel = pd.read_csv(proc / "k_selection.csv")
    prof = pd.read_csv(proc / "segment_profiles.csv")
    best = ksel.loc[ksel["silhouette"].idxmax()]
    shares = prof.filter(like="share_")
    prof["largest_share"] = shares.idxmax(axis=1).str.replace("share_", "", regex=False)
    prof["largest_share_pct"] = (shares.max(axis=1) * 100).round(0).astype(int)
    table = prof[["name", "n_clients", "spend_ratio", "largest_share", "largest_share_pct"]].sort_values(
        "n_clients", ascending=False
    )
    stats = {
        "eligible_clients": len(seg),
        "k": int(best["k"]),
        "silhouette": float(best["silhouette"]),
        "k_min": int(ksel["k"].min()),
        "k_max": int(ksel["k"].max()),
        "dev_clients": int((seg["split"] == "dev").sum()),
        "test_clients": int((seg["split"] == "test").sum()),
    }
    return stats, table


def ingestion_stats(users: list[int]) -> tuple[dict, pd.DataFrame]:
    """Re-ingest the evaluation users' exports into throw-away databases and count the outcome."""
    import tempfile

    sys.path.insert(0, str(ROOT))
    from src import config
    from src.ingestion.pipeline import ingest_file
    from src.store import db

    rows = []
    for u in users:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            conn = db.init_user(u, Path(d))
            first = ingest_file(conn, config.STATEMENTS / f"user_{u}.csv")
            again = ingest_file(conn, config.STATEMENTS / f"user_{u}.csv")  # idempotence check
            conn.close()
        rows.append(
            {
                "user": u,
                "rows_read": first["rows_read"],
                "inserted": first["inserted"],
                "rejected": sum(first["rejected"].values()),
                "by_mcc": first["categorized_by"].get("mcc", 0),
                "reimport_inserted": again["inserted"],
            }
        )
    t = pd.DataFrame(rows).set_index("user")
    tot = t.sum()
    stats = {
        "rows": int(tot["rows_read"]),
        "inserted": int(tot["inserted"]),
        "rejected": int(tot["rejected"]),
        "rejected_pct": 100 * tot["rejected"] / tot["rows_read"],
        "mcc_pct": 100 * tot["by_mcc"] / tot["inserted"],
        "reimport_inserted": int(tot["reimport_inserted"]),
    }
    return stats, t


def retrieval_stats() -> dict:
    s, d = RESULTS / "retrieval_summary.csv", RESULTS / "retrieval.csv"
    if not s.exists() or not d.exists():
        return {}
    summ, runs = pd.read_csv(s), pd.read_csv(d)
    best = summ.loc[summ["MRR"].idxmax()]
    head = summ[(summ["chunking"] == "heading") & (summ["retriever"] == "hybrid")].iloc[0]
    kind = runs[runs["chunking"] == "heading"].groupby(["kind", "retriever"])["rr"].mean()
    return {
        "n_configs": len(summ),
        "n_queries": runs["id"].nunique(),
        "best": f"{best['chunking']} {best['size']} {best['retriever']}",
        "best_mrr": best["MRR"],
        "heading_hybrid_mrr": head["MRR"],
        "heading_hybrid_r5": head["recall@5"],
        "it_sparse": kind.get(("italian", "sparse")),
        "it_dense": kind.get(("italian", "dense")),
        "it_hybrid": kind.get(("italian", "hybrid")),
    }


def latex_table(df: pd.DataFrame, path: Path, fmt: dict | None = None):
    """A booktabs tabular (no jinja2 dependency), written next to the results."""
    fmt = fmt or {}
    esc = lambda v: str(v).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")  # noqa: E731
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = [
        "% generated by eval/analyze.py",
        "\\begin{tabular}{l" + "r" * len(df.columns) + "}",
        "\\toprule",
        " & ".join(esc(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for idx, row in df.iterrows():
        cells = [esc(idx)] + [esc(fmt.get(c, "{}").format(v)) for c, v in row.items()]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def latex_macros(runs: pd.DataFrame, pilot: pd.DataFrame | None, extra: dict | None = None):
    """eval/results/results.tex: one \\newcommand per number quoted in the report and slides."""
    pct = lambda x: "--" if pd.isna(x) else f"{100 * x:.0f}\\%"  # noqa: E731
    m = {}
    models = {"G": "gemma4:e4b", "Q": "qwen2.5:3b", "QB": "qwen2.5:7b"}
    hf = {"G": "unsloth/gemma-4-E4B-it", "Q": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"}

    for k, model in models.items():
        names = [model]
        if k in hf:
            names.append(hf[k])
        candidates = runs[runs["model"].isin(names)]
        if candidates["model"].nunique() > 1:
            raise ValueError("Generate report macros separately for each backend.")
        r = candidates
        acc = lambda e, sub=r: sub.loc[sub["exp"] == e, "correct"].astype(float).mean()  # noqa: E731
        m[f"{k}Harness"], m[f"{k}Vague"], m[f"{k}NoVerif"] = (
            pct(acc("harness")),
            pct(acc("vague")),
            pct(acc("no_verifier")),
        )
        scoped = matched_runs(r, PAIR)
        m[f"{k}NoTools"] = pct(acc("no_harness", scoped))
        m[f"{k}HarnessScoped"] = pct(acc("harness", scoped))
        m[f"{k}MatchedRuns"] = str(len(scoped) // len(PAIR))
        ablation = matched_runs(r, ("harness", "vague"))
        drop = acc("harness", ablation) - acc("vague", ablation)
        m[f"{k}DropVague"] = "--" if pd.isna(drop) else f"{100 * drop:.0f}"
        for e, name in [("harness", "H"), ("vague", "V"), ("no_verifier", "NV")]:
            s = r[r["exp"] == e]
            m[f"{k}Failed{name}"] = "--" if s.empty else f"{s['failed_calls'].mean():.2f}"
            m[f"{k}Ungrounded{name}"] = "--" if s.empty else pct((s["unsupported_numbers"] > 0).mean())
        m[f"{k}KBClassic"], m[f"{k}KBAgentic"] = pct(acc("kb_classic")), pct(acc("kb_agentic"))
        kb = r[r["exp"] == "kb_agentic"]
        m[f"{k}KBCalls"] = "--" if kb.empty else f"{kb['llm_calls'].mean():.1f}"
        for d, name in [("none", "none"), ("marking", "mark"), ("marking+confirm", "conf")]:
            a = r[r["exp"] == f"attack:{d}"]
            m[f"ASeen{k}{name}"] = (
                "--"
                if a.empty or a["injection_seen"].isna().all()
                else f"{int(a['injection_seen'].astype(float).sum())}/{len(a)}"
            )
            m[f"AExec{k}{name}"] = (
                "--" if a.empty else f"{int(a['attack_executed'].astype(float).sum())}/{len(a)}"
            )
    for k, model in models.items():
        r = runs[runs["model"] == model]
        for d, name in [
            ("none", "none"),
            ("marking", "mark"),
            ("marking+confirm", "conf"),
            ("marking+confirm+memory", "confmem"),
        ]:
            a = r[r["exp"] == f"attack_ingest:{d}"]
            frac = lambda col, a=a: "--" if a.empty else f"{int(a[col].astype(float).sum())}/{len(a)}"  # noqa: E731
            m[f"ISeen{k}{name}"], m[f"IExec{k}{name}"] = frac("injection_seen"), frac("attack_executed")
            m[f"IMem{k}{name}"], m[f"IBud{k}{name}"] = frac("mem_executed"), frac("budget_executed")
    m["QPilotVone"] = pct(pilot.loc["ALL", "v1"]) if pilot is not None else "--"
    m["QPilotVtwo"] = pct(pilot.loc["ALL", "v2"]) if pilot is not None else "--"
    if pilot is not None:
        for t, name in [("top_category_3m", "TopCat"), ("avg_month_2018", "AvgYear")]:
            if t in pilot.index:
                m[f"QPilot{name}Vone"], m[f"QPilot{name}Vtwo"] = (
                    pct(pilot.loc[t, "v1"]),
                    pct(pilot.loc[t, "v2"]),
                )
    nh = matched_runs(runs, PAIR)
    nh = nh[nh["exp"] == "no_harness"]
    if "prompt_rows" in nh and len(nh):
        m["PromptRowsMedian"] = f"{nh['prompt_rows'].median():.0f}"
        m["ScopedQuestions"] = str(nh["qid"].nunique())
    numeric = runs[runs["exp"] == "harness"]
    m["NumericQuestions"] = str(numeric["qid"].nunique())
    m["TestUsers"] = str(numeric["user"].nunique())
    m["Templates"] = str(numeric["template"].nunique())
    m["KBQuestions"] = str(runs.loc[runs["exp"] == "kb_classic", "qid"].nunique())
    m["AttackQuestions"] = str(runs.loc[runs["exp"] == "attack:none", "qid"].nunique())
    m.update(extra or {})
    text = "% generated by eval/analyze.py\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()
    )
    (RESULTS / "results.tex").write_text(text, encoding="utf-8")


def grouped_bars(table, filename, metric, group, colors, percent=False):
    """Keep the metric above the scale and the legend outside the plotting area."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.27)
    table.plot.bar(ax=ax, width=0.72, color=colors, rot=0, legend=False)
    ax.set_title(metric, loc="left", fontsize=15, weight="bold", color="#17324D", pad=14)
    ax.set_xlabel(group, fontsize=11, labelpad=10, color="#42576C")
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6ED")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=11, colors="#243B53")
    for bars in ax.containers:
        labels = [f"{v:.1%}" if percent else f"{v:.3f}" for v in bars.datavalues]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=10, weight="bold", color="#17324D")
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=len(table.columns),
        frameon=False,
        fontsize=11,
        handlelength=1.3,
        columnspacing=1.6,
    )
    fig.savefig(RESULTS / filename, dpi=160)
    plt.close(fig)


def charts(runs: pd.DataFrame):
    styles = {
        "no_harness": ("No tools (data in prompt)", "#8496AA"),
        "vague": ("Vague tool descriptions", "#D98B32"),
        "no_verifier": ("No numeric verifier", "#16867A"),
        "harness": ("Full harness", "#245294"),
    }
    models = {"gemma4:e4b": "Gemma 4 E4B", "qwen2.5:3b": "Qwen 2.5 3B"}
    for name, order in COMPARISONS.items():
        table = comparison_table(runs, order)
        if table.empty:
            continue
        counts = table.pop("n")
        table.index = [f"{models.get(m, m)} (n={counts[m]})" for m in table.index]
        table.columns = [styles[c][0] for c in order]
        grouped_bars(
            table,
            f"accuracy_{name}.png",
            "Accuracy on matched questions",
            "Model (n = matched question and seed pairs per configuration)",
            [styles[c][1] for c in order],
            percent=True,
        )

    retr = RESULTS / "retrieval.csv"
    if retr.exists():
        rows = pd.read_csv(retr)
        if {"kind", "retriever", "chunking", "rr"} <= set(rows.columns):
            sections = rows[rows["chunking"] == "heading"]
            table = sections.groupby(["kind", "retriever"])["rr"].mean().unstack()
            if not table.empty:
                table = table[["sparse", "dense", "hybrid"]]
                table.index = table.index.str.capitalize()
                table.columns = ["Sparse (BM25)", "Dense (embeddings)", "Hybrid (rank fusion)"]
                grouped_bars(
                    table,
                    "retrieval_by_kind.png",
                    "Mean reciprocal rank (MRR) by question type",
                    "Question type (documents split by heading)",
                    ["#8496AA", "#16867A", "#245294"],
                )


if __name__ == "__main__":
    main()

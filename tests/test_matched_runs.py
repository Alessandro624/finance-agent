import pandas as pd
import pytest

from eval import analyze


def partial():
    return pd.DataFrame(
        [
            ("gemma4:e4b", 0, "harness", True),
            ("gemma4:e4b", 0, "no_harness", False),
            ("gemma4:e4b", 1, "harness", False),
            ("gemma4:e4b", 1, "vague", True),
            ("qwen2.5:3b", 1, "no_harness", True),
        ],
        columns=["model", "seed", "exp", "correct"],
    ).assign(qid="q1", template="monthly", user=1, failed_calls=0, unsupported_numbers=0)


def test_pair_survives_partial_ablation(tmp_path, monkeypatch):
    runs = partial()
    table = analyze.comparison_table(runs, analyze.PAIR)
    assert table.to_dict("index") == {"gemma4:e4b": {"harness": 1, "no_harness": 0, "n": 1}}
    assert analyze.comparison_table(runs, analyze.ALL_CONFIGS).empty

    monkeypatch.setattr(analyze, "RESULTS", tmp_path)
    analyze.latex_macros(runs, None)
    macros = (tmp_path / "results.tex").read_text()
    assert r"\newcommand{\GHarnessScoped}{100\%}" in macros
    assert r"\newcommand{\GNoTools}{0\%}" in macros
    assert r"\newcommand{\QNoTools}{--}" in macros


def test_four_way_requires_every_config_on_same_question_and_seed():
    runs = partial()
    extra = runs.iloc[[0, 0]].assign(exp=["vague", "no_verifier"])
    assert analyze.matched_runs(pd.concat([runs, extra.assign(qid="q2")]), analyze.ALL_CONFIGS).empty

    table = analyze.comparison_table(pd.concat([runs, extra]), analyze.ALL_CONFIGS)
    assert table.loc["gemma4:e4b", "n"] == 1
    assert table.loc["gemma4:e4b", "harness"] == 1

    with pytest.raises(ValueError, match="Duplicate"):
        analyze.matched_runs(pd.concat([runs, runs]), analyze.PAIR)

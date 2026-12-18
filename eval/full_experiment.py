"""Run the full benchmark sequentially in a separate output directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--models", nargs="+", default=["gemma4:e4b", "qwen2.5:3b", "qwen2.5:7b"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 123])
    p.add_argument("--limit", type=int)
    p.add_argument("--skip-retrieval", action="store_true")
    a = p.parse_args()

    if not a.run_id.replace("-", "").replace("_", "").isalnum():
        p.error("Use a simple run ID.")

    out = ROOT / "eval" / "experiments" / a.run_id
    env = dict(os.environ, FINANCE_RESULTS=str(out))

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)

    for model in a.models:
        run(
            "eval/run_eval.py",
            "--model",
            model,
            "--exp",
            "harness",
            "no_harness",
            "vague",
            "no_verifier",
            "kb_classic",
            "kb_agentic",
            "attack",
            "attack_ingest",
            "scope",
            "--seeds",
            *map(str, a.seeds),
            *(["--limit", str(a.limit)] if a.limit else []),
        )

    if not a.skip_retrieval:
        run("eval/eval_retrieval.py")

    run("eval/analyze.py")
    print(out)


if __name__ == "__main__":
    main()

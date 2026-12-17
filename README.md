# Personal Finance Manager: a neurosymbolic agent harness

An agent that reads a user's bank exports, reports expenses, partitions a budget, tracks savings
goals and raises alerts. The language model (an instruct model of at most 10B parameters, run in
4 bit) only **proposes** actions; every number is computed by deterministic tools behind an MCP
server, and the harness verifies that the answer contains only numbers produced by those tools.

## Architecture

```text
user ──> Agent loop (src/agent.py) ───────────────────────────────────────────────┐
          · system prompt (src/prompts.py) + memory (memory/) + skills index      │
          · parser of tool calls (src/llm.py: Gemma 4 / Qwen / JSON formats)      │
          · guardrails (src/guardrails.py): untrusted marking, confirmation,      │
            numeric verifier · context clearing · loop detection                  │
          │ local tools: remember, load_skill (skills/*/SKILL.md)                 │
          │ MCP client, stdio (src/mcp_client.py)                                 │
          ▼                                                                       │
     MCP server "finance" (src/mcp_server.py), 15 tools                           │
          ingest_file · add_transaction · get_summary · get_top_expenses ·        │
          find_transactions · partition_budget · set_budget · get_budget ·        │
          check_alerts · create_savings_goal · add_savings_contribution ·         │
          savings_progress · get_user_profile · compare_with_peers ·              │
          search_finance_kb                                                       │
          │                                │                                      │
          ▼                                ▼                                      │
  SQLite per user (src/store)      Knowledge base data/kb/*.md                    │
  transactions, budgets, goals     hybrid index: dense + BM25 + RRF (src/retrieval)
  ▲                                                                               │
  ingestion pipeline (src/ingestion): load CSV/JSON -> normalize -> validate ->   │
  categorize (file > MCC table > keywords > optional LLM) -> dedup -> store  ◄────┘
```

| Requirement | Where |
| --- | --- |
| MCP server with >= 3 tools | `src/mcp_server.py` (15 tools, FastMCP) |
| Knowledge representation | SQLite per user (`src/store/schema.sql`), markdown KB, memory notes, segment profiles |
| Agentic knowledge retrieval | `search_finance_kb` (hybrid retrieval) and `find_transactions`, called when the model decides |
| Document ingestion pipeline | `src/ingestion/` (CSV/JSON bank exports) + KB chunking/indexing |

## Data

Kaggle `computingvictor/transactions-fraud-datasets` (Apache 2.0): 13.3M card transactions of
1,219 clients (2010-2019), user profiles (income, debt, credit score), MCC code table.

* `scripts/segment_clients.py`: features of all 1,138 eligible clients over 5 years, k-means
  (k=5 by silhouette), named segments, per-segment medians (peers), dev/test split, one
  "protagonist" per segment.
* `scripts/export_statements.py`: one bank export per user, raw format, no card numbers.
* `data/mcc_categories.json`: MCC -> 12 spending categories (symbolic categorization).
* `data/kb/`: 11 documents on personal finance; `data/kb_poisoned/`: same KB with a prompt injection.
* `eval/injection.py` (experiment `attack_ingest`): a second indirect injection, hidden in the description
  of two transactions of the bank export and stored by the ingestion pipeline. It reaches the model through
  everyday tools (top expenses, transaction search) and targets `remember` (memory poisoning: the note lands
  in the system prompt of later sessions) and `set_budget`. Defense levels: none, marking, marking+confirm,
  marking+confirm+memory (default policy). Only the third level exempts `remember` from confirmation in the isolated experiment.

## Run

Local (Windows/Linux, Ollama for the model):

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
python scripts/segment_clients.py
python scripts/export_statements.py
python scripts/export_statements.py --per-segment 1 --split test
python -m pytest -q
ollama pull gemma4:e4b
python eval/eval_retrieval.py
python eval/build_gold_set.py
python eval/run_eval.py --exp harness no_harness vague no_verifier kb_classic kb_agentic attack --model gemma4:e4b
python eval/run_eval.py --exp harness no_harness vague no_verifier kb_classic kb_agentic attack --model qwen2.5:3b
python eval/run_eval.py --exp harness no_harness vague no_verifier kb_classic kb_agentic attack --model qwen2.5:7b
python eval/run_eval.py --exp attack_ingest --model gemma4:e4b --seeds 0 1
python eval/run_eval.py --exp attack_ingest --model qwen2.5:3b --seeds 0 1
python eval/analyze.py          # -> eval/results/: summary.md, charts, results.tex, tables/*.tex
```

Colab: open `main.ipynb` (Unsloth backend, T4 GPU).

Notes

* The system lives on 2019-10-31, the last day of the dataset (`src/config.py`).
* `eval/results/traces/*.jsonl` hold one record per run (answer, tool calls, metrics) and are the
  source of truth; `runs_*.csv` are flat views. `run_eval.py` resumes from them.
* `eval/results/pilot/` holds the first run with the v1 tool interface (tool interface v1 vs v2 in `summary.md`).
* The MCP server builds the knowledge-base index before serving: loading torch from inside the
  running stdio loop hangs on Windows (`FINANCE_KB_PRELOAD=0` disables it).
  The embedding model loads from the local cache first. If missing, it downloads on first use.
  Set `HF_HUB_OFFLINE=1` only if all required models are already cached and you want to prevent Hub access.

## Layout

```text
src/        harness (agent, llm, prompts, guardrails, memory, skills), MCP server/client,
            store, ingestion, finance (reports, budget, alerts, savings, peers), retrieval
scripts/    data preparation          eval/      experiments and analysis
skills/     SKILL.md procedures        tests/     pytest (deterministic layer + scripted agent)
data/       kb, statements, processed segments, eval gold sets (raw dataset not included)
```

# Personal Finance Manager

A tool-using AI agent for personal finance. Ask "How much did I spend on groceries last month?" and the language model selects the tools to call. Python calculates the totals from your transactions, and the agent explains the result. You can also explore budgets, savings goals and spending forecasts.

## Architecture

```mermaid
flowchart TD
    UI[Notebook or Streamlit dashboard] <--> Agent[Finance agent]
    Agent <--> LLM[Gemma or Qwen]
    Agent <-->|Validated tool calls and results| MCP[MCP server]
    MCP <--> DB[(SQLite per account)]
    MCP --> KB[Finance knowledge base]
    Files[CSV or JSON statements] --> Import[Import and categorization] --> DB
```

## Notebooks

Open either notebook from the project root in Jupyter. In Colab, upload the project ZIP to **Files** before running the setup cell. Run the cells in order. Setup installs dependencies and downloads missing models on first use.

| Notebook | What to do |
| --- | --- |
| [main.ipynb](main.ipynb) | Explore a temporary account, inspect tool calls and read evaluation results. Set `RUN_AGENT = False` to skip chat inference. |
| [dashboard.ipynb](dashboard.ipynb) | Launch the dashboard, import a statement and ask questions. Chat is read-only. Use the forms to save changes. |

Choose `MODEL = "gemma"` or `"qwen"`. Use Ollama locally, including on CPU, or select a GPU runtime for Unsloth in Colab.

**Use sample data only.** Anyone with the optional public dashboard link can edit the demo account. Run the shutdown cell when finished.

## Run locally

Start Ollama and activate your Python environment in the project root. Pull only the model you need for the dashboard, or both for the benchmark.

```bash
python -m pip install -r requirements-ui.txt
ollama pull gemma4:e4b
ollama pull qwen2.5:3b
python -m streamlit run dashboard.py
```

For voice input, run `python -m pip install -r requirements-voice.txt` before starting Streamlit.

## Data

The repository includes prepared statements, client profiles and segmentation results. Both notebooks and the evaluation can run without downloading the original dataset.

To rebuild the data from scratch, download the [Kaggle dataset](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets) and place `transactions_data.csv` and `users_data.csv` in `data/raw/`.

```bash
python scripts/segment_clients.py
python scripts/export_statements.py
python scripts/export_statements.py --per-segment 1 --split test
python eval/build_gold_set.py
```

## Tests and evaluation

Run the tests and a short Ollama trial before starting the full benchmark.

```bash
python -m pytest -q
python eval/full_experiment.py --run-id smoke --models gemma4:e4b qwen2.5:3b --seeds 0 --limit 1
python eval/full_experiment.py --run-id baseline --models gemma4:e4b qwen2.5:3b --seeds 0 42 123
```

For a single model, use `--models qwen2.5:3b` or `--models gemma4:e4b` with a new run ID. Repeat an unchanged command to resume.

Results are saved in `eval/experiments/<run-id>/`. Set `RUN_ID = "baseline"` in the main notebook to view the full run. The default `None` shows the bundled report from `eval/results/`.

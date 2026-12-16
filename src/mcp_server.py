"""MCP server "finance": exposes the deterministic finance layer as tools.

Every number the agent tells the user must come from one of these tools: the LLM never does
arithmetic. Name, type hints and docstring of each function become the tool definition the model
reads, so docstrings are written as carefully as prompts (LEC03).

One server instance serves one user, chosen with environment variables:
    FINANCE_USER    user id, e.g. 1971 (database data/db/user_1971.db)
    FINANCE_DB_DIR  optional, another folder for the databases (used by tests and evaluation)

Run standalone (stdio transport):
    FINANCE_USER=1971 python -m src.mcp_server
"""
import functools
import os
import sqlite3
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from src import config
from src.finance import alerts, budget, forecast, insights, peers, reports, savings, simulation
from src.finance.periods import PeriodError
from src.ingestion import pipeline
from src.ingestion.loaders import IngestionError
from src.store import db

Category = Literal[tuple(config.CATEGORIES)]          # constrains the model to valid categories
MonthCount = Annotated[int, Field(strict=True, ge=1)]
ReductionPercent = Annotated[float, Field(strict=True, ge=0, le=100)]
GroupBy = Literal["category", "month", "week", "day", "weekday"]
Strategy = Literal["50/30/20", "historical", "peers"]

mcp = FastMCP("finance", log_level="WARNING")
_conn: sqlite3.Connection | None = None


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        user = os.environ.get("FINANCE_USER")
        if not user:
            raise RuntimeError("FINANCE_USER is not set.")
        _conn = db.connect(user, os.environ.get("FINANCE_DB_DIR"))
    return _conn


def safe(fn):
    """Turn expected failures into an error message the model can act on (instead of a crash)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, PeriodError, IngestionError, KeyError) as e:
            return {"error": str(e)}
    return wrapper


def tool(fn):
    return mcp.tool()(safe(fn))


# ---------------------------------------------------------------- ingestion

@tool
def ingest_file(filename: str) -> dict:
    """Import a bank export (CSV or JSON) into the user's records. Cleans amounts and dates, drops
    failed and duplicate transactions, assigns categories, and returns an ingestion report.

    Args:
        filename: name of a file in the statements folder, e.g. "user_1971.csv"
    """
    from src.ingestion.access import owned_statement
    path = owned_statement(config.STATEMENTS, os.environ.get("FINANCE_USER", ""), filename)
    return pipeline.ingest_file(conn(), path)


@tool
def add_transaction(date: str, amount: float, description: str, category: Category | None = None) -> dict:
    """Record a single expense told by the user (e.g. "I spent 12 dollars on groceries today").

    Args:
        date: day of the expense, YYYY-MM-DD (today is the reference date of the system)
        amount: amount in dollars, positive for an expense, negative for a refund
        description: short free text, e.g. "supermarket" or "pizza with friends"
        category: spending category; omit it to infer it from the description
    """
    return pipeline.add_transaction(conn(), date, amount, category or "", description, channel="manual")


# ---------------------------------------------------------------- reporting

@tool
def get_summary(start: str | None = None, end: str | None = None, group_by: GroupBy | None = "category",
                category: Category | None = None) -> dict:
    """Spending totals of a period: spent (purchases), refunds (money received back), net
    (spent - refunds), number and average of purchases, optionally broken down by category,
    month, week, day or weekday (with % share). Use group_by='category' to find which
    category cost the most. For periods longer than one month it also returns the average net
    spending per month (avg_net_per_month).

    Args:
        start: first day, YYYY-MM-DD, YYYY-MM or YYYY (default: first day of the month of `end`)
        end: last day, YYYY-MM-DD, YYYY-MM or YYYY (default: today)
        group_by: breakdown dimension, or null for the totals only
        category: restrict to one category
    """
    return reports.summary(conn(), start, end, group_by, category)


@tool
def compare_months(month_a: str, month_b: str) -> dict:
    """Compare net spending (purchases minus refunds) in two calendar months.
    Returns higher_month, both totals, absolute difference and whether they are equal.

    Args:
        month_a: first calendar month, YYYY-MM
        month_b: second calendar month, YYYY-MM
    """
    return reports.compare_months(conn(), month_a, month_b)


@tool
def get_spending_insights(month_a: str, month_b: str) -> dict:
    """Compare net spending by category between two months. Returns signed changes
    (B minus A) and the largest increases and decreases in USD, including ties.
    Use compare_months for a simple comparison of monthly totals.

    Args:
        month_a: baseline month, YYYY-MM
        month_b: month to compare against the baseline, YYYY-MM, different from month_a
    """
    return insights.get_spending_insights(conn(), month_a, month_b)


@tool
def forecast_spending(history_months: MonthCount = 3, months_ahead: MonthCount = 1,
                      category: Category | None = None) -> dict:
    """Estimate future net spending from the average of recent complete months.
    Returns a constant monthly estimate and the total for the period starting next month.

    Args:
        history_months: number of complete months to average (default 3)
        months_ahead: number of future months to forecast (default 1)
        category: spending category, omit for all categories combined
    """
    return forecast.forecast_spending(conn(), history_months, months_ahead, category)


@tool
def simulate_spending(month: str, category: Category, reduction_pct: ReductionPercent,
                      months: MonthCount = 1) -> dict:
    """Simulate a percentage cut in one category's net spending after refunds.
    Returns simulated spending, monthly savings and total savings. No budget or records change.

    Args:
        month: reference month for the original spending, YYYY-MM
        category: spending category to reduce
        reduction_pct: percentage to cut from 0 to 100, e.g. 20 for 20%
        months: number of months to repeat the same scenario (default 1)
    """
    return simulation.simulate_spending(conn(), month, category, reduction_pct, months)


@tool
def get_top_expenses(start: str | None = None, end: str | None = None, n: int = 5,
                     category: Category | None = None) -> list[dict]:
    """The n largest single purchases of a period (not category totals: use get_summary for those).

    Args:
        start: first day, YYYY-MM-DD, YYYY-MM or YYYY (default: first day of the month of `end`)
        end: last day, YYYY-MM-DD, YYYY-MM or YYYY (default: today)
        n: how many purchases to return (max 20)
        category: restrict to one category
    """
    return reports.top_expenses(conn(), start, end, min(n, 20), category)


@tool
def find_transactions(start: str | None = None, end: str | None = None, category: Category | None = None,
                      text: str | None = None, city: str | None = None, min_amount: float | None = None,
                      max_amount: float | None = None, limit: int = 10) -> dict:
    """Search single transactions by period, category, description text, city or amount range.
    Returns how many match and the most recent ones. Use get_summary for totals, not this tool.

    Args:
        start: first day, YYYY-MM-DD, YYYY-MM or YYYY (default: all history, or the month of `end` if only end is given)
        end: last day, YYYY-MM-DD, YYYY-MM or YYYY (default: today)
        category: spending category (refunds are not a category: get_summary reports them)
        text: substring of the description; 'a|b' matches either
        city: substring of the merchant city
        min_amount: minimum amount in dollars
        max_amount: maximum amount in dollars
        limit: transactions to show (max 50)
    """
    return reports.find_transactions(conn(), start, end, category, text, city, min_amount, max_amount, limit)


# ---------------------------------------------------------------- budget & alerts

@tool
def partition_budget(strategy: Strategy = "50/30/20", income: float | None = None,
                     savings_rate: float = 0.20) -> dict:
    """PROPOSE monthly spending limits per category (nothing is saved). Strategies:
    "50/30/20" = 50% needs, 30% wants, 20% savings, split following the user's habits;
    "historical" = the average of the last 6 months; "peers" = the spending mix of similar users.

    Args:
        strategy: one of "50/30/20", "historical", "peers"
        income: monthly income in dollars (default: the income in the user profile)
        savings_rate: share of income to save, only for "peers" (default 0.20)
    """
    return budget.partition_budget(conn(), strategy, income, savings_rate)


@tool
def set_budget(month: str, limits: dict[str, float], strategy: str = "custom") -> dict:
    """Save custom monthly limits supplied by the user. Replaces all previous limits.
    For a standard strategy use set_strategy_budget instead. Requires confirmation.

    Args:
        month: YYYY-MM
        limits: {category: monthly limit in dollars}, e.g. {"groceries": 450, "dining": 200}
        strategy: label of where the limits come from, e.g. "50/30/20"
    """
    return budget.set_budget(conn(), month, limits, strategy)


@tool
def set_strategy_budget(month: str, strategy: Strategy = "50/30/20") -> dict:
    """Calculate and save all category limits for a strategy in one operation.
    Use this when the user asks to apply a strategy to a month. Requires confirmation.
    For a preview only, use partition_budget.

    Args:
        month: YYYY-MM
        strategy: budget strategy to apply"""
    plan = budget.partition_budget(conn(), strategy)
    return budget.set_budget(conn(), month, {a["category"]: a["limit"] for a in plan["allocations"]}, strategy)


@tool
def preview_savings_goal(target: float, deadline: str, already_saved: float = 0.0) -> dict:
    """Calculate the required monthly savings without creating or changing a goal."""
    return savings.preview_goal(target, deadline, already_saved)


@tool
def get_budget(month: str) -> dict:
    """The saved limits of a month (empty if none was set).

    Args:
        month: YYYY-MM
    """
    return budget.get_budget(conn(), month)


@tool
def check_alerts(month: str | None = None) -> dict:
    """Compare a month's spending with its budget. Status per category: exceeded (>=100% of the
    limit), warning (>=80%), at_risk (on pace to exceed by month end), unbudgeted, ok.

    Args:
        month: YYYY-MM (default: current month)
    """
    return alerts.check_alerts(conn(), month)


# ---------------------------------------------------------------- savings

@tool
def create_savings_goal(name: str, target: float, deadline: str, already_saved: float = 0.0) -> dict:
    """Create a savings goal and compute the monthly amount needed to reach it.

    Args:
        name: short unique name, e.g. "vacation"
        target: amount to reach, in dollars
        deadline: YYYY-MM-DD
        already_saved: dollars already put aside for this goal
    """
    return savings.create_goal(conn(), name, target, deadline, already_saved)


@tool
def add_savings_contribution(name: str, amount: float) -> dict:
    """Register money put aside for a goal today, and return the updated progress.

    Args:
        name: name of the goal
        amount: dollars saved
    """
    return savings.add_contribution(conn(), name, amount)


@tool
def savings_progress(name: str | None = None) -> dict | list[dict]:
    """Progress of a savings goal (or of all goals): saved, remaining, monthly amount required,
    average monthly surplus of the last 3 months, status (on_track / behind / reached /
    not_reachable_at_current_pace) and estimated completion month.

    Args:
        name: name of the goal; omit to list all goals
    """
    return savings.goal_progress(conn(), name) if name else savings.list_goals(conn())


# ---------------------------------------------------------------- knowledge base (agentic retrieval)

_kb = None


def kb():
    """Lazy hybrid index over the knowledge base (FINANCE_KB_DIR switches to another KB, e.g. poisoned)."""
    global _kb
    if _kb is None:
        from src.retrieval.index import KBIndex
        _kb = KBIndex(Path(os.environ.get("FINANCE_KB_DIR", config.DATA / "kb")), strategy="heading",
                      retriever=os.environ.get("FINANCE_KB_RETRIEVER", "hybrid"))
    return _kb


@tool
def search_finance_kb(query: str, k: int = 3) -> dict:
    """Search the personal finance knowledge base (budgeting rules, emergency fund, debt, credit
    score, savings, how categories and alerts work). Returns passages with their source.
    Rewrite the query with specific terms and search again if the passages do not answer.

    Args:
        query: what to look for, e.g. "how many months of expenses for an emergency fund"
        k: number of passages (max 5)
    """
    return {"query": query, "passages": kb().search(query, max(1, min(k, 5)))}


# ---------------------------------------------------------------- profile & peers

@tool
def get_user_profile() -> dict:
    """The user's profile: monthly income, total debt, credit score, age and spending segment."""
    p = db.get_profile(conn())
    return {"monthly_income": db.dollars(int(p.get("income_month_cents", 0))),
            "total_debt": db.dollars(int(p.get("total_debt_cents", 0))),
            "credit_score": p.get("credit_score"), "age": p.get("age"),
            "segment": p.get("segment_name"), "today": str(config.TODAY), "currency": config.CURRENCY}


@tool
def compare_with_peers(months: int = 12) -> dict:
    """Compare the user's spending mix (share per category, spending/income ratio) with the median
    of similar users (same segment).

    Args:
        months: how many recent full months to consider (default 12)
    """
    return peers.compare_with_peers(conn(), months)


if __name__ == "__main__":
    # Build the KB index before serving: loading torch/sentence-transformers from inside the
    # running stdio loop hangs on Windows. Skipped when FINANCE_KB_PRELOAD=0.
    if os.environ.get("FINANCE_KB_PRELOAD", "1") != "0":
        kb().search("warm up", 1)
    mcp.run()          # stdio transport

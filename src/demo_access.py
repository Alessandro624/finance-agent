"""Allowlist enforced independently of the model's requested tool."""

from src.finance import alerts, budget


def budget_rows(conn, month):
    if not budget.get_budget(conn, month)["limits"]:
        return []
    return alerts.check_alerts(conn, month)["details"]


class ReadOnlyMCP:
    allowed = {
        "get_summary",
        "compare_months",
        "get_spending_insights",
        "forecast_spending",
        "simulate_spending",
        "get_top_expenses",
        "find_transactions",
        "partition_budget",
        "preview_savings_goal",
        "get_budget",
        "check_alerts",
        "savings_progress",
        "get_user_profile",
        "compare_with_peers",
        "search_finance_kb",
    }

    def __init__(self, client):
        self.client = client

    def tools_for_chat_template(self):
        return [t for t in self.client.tools_for_chat_template() if t["function"]["name"] in self.allowed]

    def call(self, name, args):
        if name not in self.allowed:
            return {"error": "Read-only dashboard"}
        return self.client.call(name, args)


def budget_request(text):
    """Route explicit edits to review while keeping questions and hypothetical changes in chat."""
    import re

    text = " ".join(text.lower().replace("\u2019", "'").split())
    if re.search(r"\b(?:not|don't|never|how much|how many|what|when|why|which|show me|did i|did we)\b", text):
        return False
    if re.search(r"\b(?:simulate|simulation|change if|how would|how could|how will)\b", text):
        return False

    return re.search(r"\bbudgets?\b", text, re.I) and re.search(
        r"\b(?:set|new|change|update|replace|create|plan|prepare|allocate|save)\b", text, re.I
    )


def budget_defaults(text, selected):
    import re
    from datetime import date
    from decimal import Decimal

    months = "january february march april may june july august september october november december".split()
    iso = re.search(r"\b((?:19|20)\d\d)-(\d{1,2})\b", text)
    named = re.search(r"\b(" + "|".join(months) + r")\s+((?:19|20)\d\d)\b", text.lower())

    if iso:
        selected = date(int(iso[1]), int(iso[2]), 1)
    elif named:
        selected = date(int(named[2]), months.index(named[1]) + 1, 1)

    amounts = re.findall(r"(?:\$\s*|\bUSD\s+)(\d+(?:,\d{3})*(?:\.\d{1,2})?)(?![\d.,]\d)", text, re.I)
    amount = Decimal(amounts[0].replace(",", "")) if len(amounts) == 1 else 0
    return selected, float(amount) if amount <= 1e9 else 0.0


def split_limits(total, categories):
    from src.store.db import cents

    share, extra = divmod(cents(total), len(categories))
    return {c: (share + (i < extra)) / 100 for i, c in enumerate(categories)}


def save_reviewed(conn, month, total, limits, previous, strategy="custom"):
    """Check totals and detect changes since the draft was opened before saving."""
    from src.store.db import cents

    if (
        total <= 0
        or not limits
        or any(v < 0 for v in limits.values())
        or sum(map(cents, limits.values())) != cents(total)
    ):
        raise ValueError("Category limits must add up to the monthly spending limit.")

    with conn:
        conn.execute("BEGIN IMMEDIATE")

        if budget.get_budget(conn, month) != previous:
            raise ValueError("The saved budget changed. Cancel and prepare a fresh draft.")
        if strategy != "custom":
            plan = budget.partition_budget(conn, strategy)
            if limits != {a["category"]: a["limit"] for a in plan["allocations"]}:
                raise ValueError("The allocation changed. Cancel and preview the strategy again.")
        return budget.set_budget(conn, month, limits, strategy=strategy)

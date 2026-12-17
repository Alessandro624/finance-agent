"""Local single-operator demo. Start with streamlit run dashboard.py."""

import os
import sqlite3
from contextlib import closing
from html import escape
from importlib.util import find_spec

import altair as alt
import pandas as pd
import streamlit as st

from src import config
from src.agent import open_user
from src.demo_access import (
    ReadOnlyMCP,
    budget_defaults,
    budget_request,
    budget_rows,
    save_reviewed,
    split_limits,
)
from src.demo_insights import insights_panel
from src.demo_model import get_model, model_options
from src.demo_workspace import DashboardAgent, assistant_settings, goals_panel, import_panel, transactions
from src.finance import budget, reports, savings
from src.finance.periods import last_full_months, month_bounds, shift_month
from src.store import db

st.set_page_config(
    page_title="Spending overview", page_icon=":material/account_balance_wallet:", layout="wide"
)


@st.cache_resource(
    scope="session", max_entries=1, on_release=lambda client: client.close(), show_spinner=False
)
def session_client(account):
    """Reuse one MCP process per session and close it when the account changes."""
    return open_user(account, ingest=False)


users = sorted(int(p.stem[5:]) for p in config.STATEMENTS.glob("user_*.csv") if p.stem[5:].isdigit())
if not users:
    st.error("No demo statements found. Export the sample accounts first.")
    st.stop()

state = st.session_state
if "saved_month" in state:
    state["report_date"] = state.pop("saved_month")
state.setdefault("report_date", config.TODAY)


def move_month(offset):
    current = state.report_date.strftime("%Y-%m")
    state.report_date = month_bounds(shift_month(current, offset))[0]


with st.sidebar:
    st.header("Workspace")
    user = st.selectbox("Sample account", users)
    st.caption("Local demo. Anyone using this page can select a sample account.")
    month_date = st.date_input(
        "Reporting month", key="report_date", min_value="2010-01-01", max_value="2100-12-31"
    )
    previous, following = st.columns(2)
    previous.button(
        "Previous",
        icon=":material/chevron_left:",
        on_click=move_month,
        args=(-1,),
        disabled=month_date.strftime("%Y-%m") == "2010-01",
        width="stretch",
    )
    following.button(
        "Next",
        icon=":material/chevron_right:",
        on_click=move_month,
        args=(1,),
        disabled=month_date.strftime("%Y-%m") == "2100-12",
        width="stretch",
    )
    models = model_options()
    preferred = os.getenv("FINANCE_DEMO_MODEL")
    model = st.selectbox("Chat model", models, index=models.index(preferred) if preferred in models else 0)

if user not in state.get("initialized_accounts", set()):
    with closing(db.init_user(user)):
        pass
    state.initialized_accounts = state.get("initialized_accounts", set()) | {user}
use_memory, use_skills = assistant_settings(user)
account = (user, model, use_memory, use_skills)
if state.get("account") != account:
    state.account = account
    state.pop("statement_preview", None)
    state.history = []
    state.context = None
    state.pop("draft", None)
    state.pop("budget_review", None)

month = month_date.strftime("%Y-%m")
start, end = map(str, month_bounds(month))
with closing(db.connect(user)) as conn:
    summary = reports.summary(conn, start, end)
    history = reports.summary(conn, shift_month(month, -5) + "-01", end, group_by="month")
    monthly = {row["month"]: row for row in history["by_month"]}
    stored_budget = budget.get_budget(conn, month)
    limits = budget_rows(conn, month)
    goals = savings.list_goals(conn)

if notice := state.pop("workspace_notice", None):
    st.success(notice)

show_chat = st.sidebar.toggle("Show assistant", value=True)
if show_chat:
    overview, chat = st.columns([3, 2], gap="large")
else:
    overview = st.container()


def render_spending(monthly, month, summary):
    """Chart monthly totals and rank categories by gross purchases before refunds."""
    if monthly:
        st.subheader("Six-month trend")
        measure = (
            st.segmented_control(
                "Trend measure",
                ["Net spending", "Purchases", "Refunds"],
                default="Net spending",
                label_visibility="collapsed",
            )
            or "Net spending"
        )
        field = {"Net spending": "net", "Purchases": "spent", "Refunds": "refunds"}[measure]
        months = [shift_month(month, i) for i in range(-5, 1)]
        trend = pd.DataFrame([{"Month": m, "Amount": monthly.get(m, {}).get(field)} for m in months])
        chart = (
            alt.Chart(trend)
            .mark_bar(cornerRadiusEnd=5, size=34)
            .encode(
                x=alt.X("Month:N", title=None, axis=alt.Axis(labelAngle=0), sort=months),
                y=alt.Y("Amount:Q", title=None, axis=alt.Axis(format="$~s")),
                color=alt.condition(alt.datum.Month == month, alt.value("#168677"), alt.value("#83b7b1")),
                tooltip=["Month:N", alt.Tooltip("Amount:Q", title=measure, format="$,.2f")],
            )
            .properties(height=185)
        )
        st.altair_chart(chart, width="stretch")
        if len(monthly) < 6:
            st.caption("Blank months have no recorded transactions.")

    st.subheader("Purchases by category")
    rows = sorted(
        (r for r in summary["by_category"] if r["spent"] > 0),
        key=lambda r: r["spent"],
        reverse=True,
    )
    if rows:
        mode = st.radio("Show", ["Top 5", "All categories"], horizontal=True)
        total = summary["total"]["spent"]
        bars = []
        for row in rows[:5] if mode == "Top 5" else rows:
            share = 100 * row["spent"] / total
            name = escape(row["category"].replace("_", " ").capitalize())
            bars.append(
                f"<li><div>{name}<b>${row['spent']:,.2f} ({share:.1f}%)</b></div>"
                f"<div class='track'><i style='width:{share:.3f}%'></i></div></li>"
            )
        st.html(
            """<style>
        .finance-bars {list-style:none;padding:0;margin:0}
        .finance-bars li {margin:0 0 .85rem}
        .finance-bars li div {display:flex;justify-content:space-between;gap:.2rem 1rem;flex-wrap:wrap;overflow-wrap:anywhere}
        .finance-bars b {font-weight:500;font-variant-numeric:tabular-nums}
        .finance-bars .track {background:color-mix(in srgb,currentColor 9%,transparent);border-radius:1rem;margin-top:.3rem}
        .finance-bars i {height:.5rem;border-radius:1rem;background:#188478}
        </style><ul class="finance-bars">"""
            + "".join(bars)
            + "</ul>"
        )
        st.caption("Shares use all purchases before refunds.")
        with st.expander("View amounts"):
            st.dataframe(
                [
                    {
                        "Category": r["category"].replace("_", " ").capitalize(),
                        "Purchases (USD)": r["spent"],
                        "Refunds (USD)": r["refunds"],
                        "Net (USD)": r["net"],
                    }
                    for r in summary["by_category"]
                ],
                hide_index=True,
            )
    else:
        st.info("No purchases this month. Open Import statement to load sample data.")


def render_plans(stored_budget, limits, goals, user):
    """Only categories with a limit count towards the budget progress bar."""
    st.subheader("Monthly budget")

    if limits:
        st.caption(f"Allocation: {stored_budget['strategy'].capitalize()}")
        limit = stored_budget["total"]
        spent = sum(row["spent"] for row in limits if row["limit"] is not None)
        remaining = limit - spent
        st.progress(
            min(1.0, max(0.0, spent / limit)) if limit else 0.0,
            text=f"Budgeted categories: ${spent:,.2f} of ${limit:,.2f}",
        )
        if remaining < 0:
            st.warning(f"${-remaining:,.2f} over budget")
        else:
            st.caption(f"${remaining:,.2f} remaining across budgeted categories")
        st.dataframe(
            [
                {
                    "Category": r["category"].replace("_", " ").capitalize(),
                    "Spent (USD)": r["spent"],
                    "Limit (USD)": r["limit"],
                    "Status": r["status"].replace("_", " ").capitalize(),
                }
                for r in limits
            ],
            hide_index=True,
        )
    else:
        st.caption("This account has no budget for the selected month.")

    st.subheader("Savings goals")
    for goal in goals:
        with st.container(border=True):
            st.write(goal["goal"])
            st.progress(
                min(1.0, max(0.0, goal["progress_pct"] / 100)),
                text=f"${goal['saved']:,.2f} of ${goal['target']:,.2f} | Due {goal['deadline']}",
            )

    if not goals:
        st.caption("No savings goals for this account.")
    goals_panel(user, goals)


with overview:
    st.title("Spending overview")
    st.caption(f"{month_date:%B %Y} | Account {user} | USD")

    prior = monthly.get(shift_month(month, -1))
    cards = []
    for label, field in [("Net spending", "net"), ("Purchases", "spent"), ("Refunds", "refunds")]:
        amount = summary["total"][field]
        comparison = "No previous month data"
        if prior and month in monthly:
            delta = amount - prior[field]
            comparison = f"{delta:+,.2f} USD vs previous month" if delta else "Same as previous month"
        cards.append(
            f"<div class='finance-card'><span>{label}</span>"
            f"<strong>${amount:,.2f}</strong><small>{comparison}</small></div>"
        )

    st.html(
        """<style>
    .finance-cards {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,10rem),1fr));gap:.8rem;margin-bottom:.6rem}
    .finance-card {border:1px solid color-mix(in srgb,currentColor 16%,transparent);border-radius:1rem;padding:.85rem}
    .finance-card:first-child {background:#11594f;color:white;border-color:#11594f}
    .finance-card strong {display:block;font-size:clamp(1.25rem,1.8vw,1.85rem);line-height:1.35;margin:.35rem 0;
                          overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
    .finance-card small {opacity:.85}
    </style><div class="finance-cards">"""
        + "".join(cards)
        + "</div>"
    )

    spending, insights, plans, ledger, imports = st.tabs(
        ["Spending", "Insights", "Budget & goals", "Transactions", "Import statement"]
    )

    with insights:
        insights_panel(user, month)

    with ledger:
        transactions(user, start, end)

    with imports:
        import_panel(user)

    with spending:
        render_spending(monthly, month, summary)

    with plans:
        render_plans(stored_budget, limits, goals, user)


def start_budget(text):
    from uuid import uuid4

    target, amount = budget_defaults(text, month_date)
    state.budget_review = dict(id=uuid4().hex, target=target, amount=amount)


def budget_editor():
    """Edit a draft without persisting it until the user confirms."""
    draft = state.budget_review
    key = draft["id"]
    st.subheader("Review monthly budget")

    if "previous" not in draft:
        strategies = {
            "custom": "Custom",
            "50/30/20": "50/30/20",
            "historical": "Historical spending",
            "peers": "Similar users",
        }
        strategy = st.selectbox(
            "Allocation", list(strategies), format_func=strategies.get, key=key + "_strategy"
        )
        if strategy != "custom":
            st.caption(
                "Strategies use the account profile and reference data. Choose Custom for a fixed spending limit."
            )
            if strategy in ("historical", "50/30/20"):
                window = last_full_months(6)
                st.caption(f"Spending history: {window[0]} to {window[-1]}. Missing months count as zero.")
        with st.form(key + "_setup"):
            target = st.date_input("Budget month (any day)", draft["target"])
            if strategy == "custom":
                total = st.number_input(
                    "Monthly spending limit (USD)",
                    min_value=0.0,
                    max_value=1e9,
                    value=draft["amount"],
                    step=0.01,
                )
                categories = st.multiselect("Categories", config.CATEGORIES, default=["groceries", "dining"])

            if st.form_submit_button("Preview limits"):
                period = target.strftime("%Y-%m")
                try:
                    with closing(db.connect(user)) as conn:
                        previous = budget.get_budget(conn, period)
                        if strategy == "custom":
                            if not categories or total <= 0:
                                raise ValueError("Enter a positive limit and select at least one category.")
                            limits = split_limits(total, categories)
                        else:
                            plan = budget.partition_budget(conn, strategy)
                            total = plan["total_budget"]
                            if total <= 0:
                                raise ValueError(
                                    "No spending to allocate. Import a statement or choose another strategy."
                                )
                            limits = {a["category"]: a["limit"] for a in plan["allocations"]}
                            draft["plan"] = plan
                except (ValueError, sqlite3.Error, FileNotFoundError, KeyError) as exc:
                    st.error(str(exc))
                else:
                    draft.update(
                        target=target,
                        period=period,
                        amount=total,
                        previous=previous,
                        limits=limits,
                        strategy=strategy,
                    )
                    st.rerun()
    else:
        previous = draft["previous"]
        st.caption(f"Account {user} | {draft['period']} | {draft['strategy'].capitalize()}")
        st.subheader(f"${draft['amount']:,.2f} spending limit")
        if previous["limits"]:
            st.warning("Confirming replaces the entire budget for this month.")
            with st.expander("Current limits"):
                st.dataframe(
                    [{"Category": c, "Current USD": v} for c, v in previous["limits"].items()],
                    hide_index=True,
                )

        edited = draft["limits"]
        if plan := draft.get("plan"):
            st.caption(
                f"Income: ${plan['income_month']:,.2f} | Planned savings: ${plan['savings_target']:,.2f}"
            )
            for note in plan["notes"]:
                st.info(note)
            st.dataframe(
                [
                    {"Category": c.replace("_", " ").capitalize(), "Limit (USD)": f"{v:,.2f}"}
                    for c, v in edited.items()
                ],
                hide_index=True,
            )
        else:
            st.caption("Edit the equal starting split. The limits must add up to the monthly total.")

        with st.form(key + "_review"):
            if not plan:
                edited = {
                    c: st.number_input(
                        c.replace("_", " ").capitalize(), min_value=0.0, max_value=1e9, value=v, step=0.01
                    )
                    for c, v in edited.items()
                }
            if st.form_submit_button("Confirm budget", type="primary"):
                try:
                    with closing(db.connect(user)) as conn:
                        saved = save_reviewed(
                            conn, draft["period"], draft["amount"], edited, previous, draft["strategy"]
                        )
                except (ValueError, sqlite3.Error, FileNotFoundError, KeyError) as exc:
                    st.error(str(exc))
                else:
                    state.history.append(("assistant", f"Saved ${saved['total']:,.2f} for {saved['month']}."))
                    state.saved_month = draft["target"]
                    state.pop("budget_review")
                    st.rerun()

    if st.button("Cancel budget draft", key=key + "_cancel"):
        state.pop("budget_review")
        state.history.append(("assistant", "Draft cancelled. The saved budget is unchanged."))
        st.rerun()


def clear_chat():
    state.history = []
    state.context = None


@st.fragment
def open_assistant():
    """Route budget edits to review and send ordinary questions to the read-only agent."""
    st.caption(
        f"Budget changes require confirmation. Reference date {config.TODAY}. Include the period in your question."
    )
    if "budget_review" in state:
        budget_editor()
        return
    clear_slot = st.empty()
    conversation = st.container(height=360 if state.history else "content", border=True)

    for role, content in state.history:
        with conversation.chat_message(role):
            st.write(content)

    if st.button("Prepare monthly budget"):
        start_budget("")
        st.rerun()

    if prompt := st.chat_input("Ask about your finances"):
        with conversation.chat_message("user"):
            st.write(prompt)

        if budget_request(prompt):
            try:
                start_budget(prompt)
                reply = "Review the spending limit and month below. Nothing has been saved."
            except ValueError:
                reply = "Please enter a valid month (YYYY-MM, 01 through 12). Nothing has been saved."
            state.history.extend([("user", prompt), ("assistant", reply)])
            st.rerun()
        status = st.empty()
        status.info("Opening the finance tools...")

        def show_progress(event, *details):
            if event == "tool":
                status.info("Tool result received. Preparing your answer...")
            elif event == "verifier":
                status.info("Checking the figures...")

        try:
            client = session_client(user)
            agent = DashboardAgent(
                get_model(model),
                ReadOnlyMCP(client),
                user,
                use_memory=use_memory,
                use_skills=use_skills,
                log=show_progress,
                confirm=lambda *_: False,
            )

            if state.context:
                agent.messages = [agent.messages[0], *state.context[1:]]
            status.info("Waiting for the local model...")
            answer = agent.chat(prompt).answer
            state.context = agent.messages
            state.history.extend([("user", prompt), ("assistant", answer)])
        except Exception as exc:
            st.error(f"Assistant unavailable. Check the model backend and MCP ({type(exc).__name__}).")
        else:
            with conversation.chat_message("assistant"):
                st.write(answer)
        finally:
            status.empty()
    elif not state.history:
        conversation.markdown("**What would you like to explore?**")
        conversation.caption("Try asking about a recent purchase, your spending forecast or a savings plan.")

    if state.history:
        clear_slot.button("Clear chat", icon=":material/delete_sweep:", on_click=clear_chat)


@st.dialog("Record an expense")
def open_recorder():
    from src.voice import voice_panel

    voice_panel(user, model, session_client, in_dialog=True)


if show_chat:
    with chat:
        st.subheader("Account assistant")
        open_assistant()

with st.sidebar:
    if (
        os.getenv("FINANCE_DEMO_VOICE", "1") == "1"
        and find_spec("faster_whisper")
        and find_spec("av")
        and st.button("Record expense", icon=":material/mic:")
    ):
        open_recorder()

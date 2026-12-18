"""Read-only views over the same finance functions used by MCP."""

from contextlib import closing

import altair as alt
import pandas as pd
import streamlit as st

from src import config
from src.finance.forecast import forecast_spending
from src.finance.insights import get_spending_insights
from src.finance.peers import compare_with_peers
from src.finance.periods import last_full_months, shift_month
from src.finance.simulation import simulate_spending
from src.store import db


def label(category):
    return category.replace("_", " ").capitalize()


def changes(conn, month):
    previous = shift_month(month, -1)
    result = get_spending_insights(conn, previous, month)
    st.caption(f"Net spending in {month} compared with {previous}. Orange means higher spending.")
    rows = pd.DataFrame(result["by_category"])
    rows = rows[rows.difference != 0].copy()
    if rows.empty:
        st.info("No category changed between these months.")
        return
    rows["Category"] = rows.category.map(label)
    chart = (
        alt.Chart(rows)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("Category:N", sort="-x", title=None, axis=alt.Axis(labelLimit=210)),
            x=alt.X("difference:Q", title="Change in USD", axis=alt.Axis(tickCount=4)),
            color=alt.condition(alt.datum.difference > 0, alt.value("#df8540"), alt.value("#249885")),
            tooltip=[
                "Category",
                alt.Tooltip("net_a:Q", title=previous, format="$,.2f"),
                alt.Tooltip("net_b:Q", title=month, format="$,.2f"),
                alt.Tooltip("difference:Q", title="Change", format="+,.2f"),
            ],
        )
    )
    st.altair_chart(chart.properties(height=max(100, 31 * len(rows))), width="stretch")


def forecast(conn):
    st.caption(
        f"Forecast reference date: {config.TODAY:%B %d, %Y}. "
        "Changing the reporting month does not change this forecast."
    )
    left, right = st.columns(2)
    history = left.selectbox("History in months", [2, 3, 6, 12], index=1)
    horizon = right.selectbox("Months ahead", [1, 2, 3, 6], index=2)
    result = forecast_spending(conn, history, horizon)
    start = result["forecast_start"]
    st.caption(
        f"Estimate for {start} through {result['forecast_end']}. Each month uses the historical average."
    )
    st.subheader(f"${result['monthly_forecast']:,.2f} per month")
    st.caption(f"Estimated total: ${result['total_forecast']:,.2f}")
    rows = [(m, v, "Recorded") for m, v in result["history_net"].items()]
    rows += [(shift_month(start, i), result["monthly_forecast"], "Estimate") for i in range(horizon)]
    frame = pd.DataFrame(rows, columns=["Month", "Net", "Series"])
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Month:O", title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("Net:Q", title="USD"),
            color=alt.Color(
                "Series:N",
                title=None,
                legend=alt.Legend(orient="top"),
                scale=alt.Scale(domain=["Recorded", "Estimate"], range=["#249885", "#879bcc"]),
            ),
            tooltip=["Month", "Series", alt.Tooltip("Net:Q", format="$,.2f")],
        )
    )
    st.altair_chart(chart.properties(height=230), width="stretch")


def simulation(conn, month):
    st.caption(f"Repeat {month} spending with a category cut. This preview leaves your budget unchanged.")
    left, right = st.columns(2)
    category = left.selectbox(
        "Category", config.CATEGORIES, index=config.CATEGORIES.index("groceries"), format_func=label
    )
    duration = right.selectbox("Duration in months", [1, 3, 6, 12], index=2)
    reduction = st.slider("Reduction (%)", 0, 100, 20)
    result = simulate_spending(conn, month, category, reduction, duration)
    if result.get("note"):
        st.info(result["note"])
    elif result["base_net"] == 0:
        st.info("No net spending in this category. Try another category.")
    else:
        st.subheader(
            f"${result['total_savings']:,.2f} saved over {duration} month{'s' if duration > 1 else ''}"
        )
        st.caption(f"Monthly savings: ${result['monthly_savings']:,.2f}")
        st.write(f"Current monthly spending: ${result['base_net']:,.2f}")
        st.progress(1.0)
        st.write(f"Simulated monthly spending: ${result['simulated_net']:,.2f}")
        st.progress(result["simulated_net"] / result["base_net"])


def peers(conn):
    result = compare_with_peers(conn)
    window = last_full_months(result["months_compared"])
    st.caption(
        f"Share of spending from {window[0]} to {window[-1]}. "
        f"Peer group: {result['segment']} ({result['segment_size']:,} users)."
    )
    rows = pd.DataFrame(result["by_category"])
    rows["Category"] = rows.category.map(label)
    rows = rows.rename(columns={"user_share_pct": "You", "peers_share_pct": "Peers"})
    rows = rows.melt(id_vars="Category", value_vars=["You", "Peers"], var_name="Group", value_name="Share")
    chart = (
        alt.Chart(rows)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("Category:N", title=None, sort=None, axis=alt.Axis(labelLimit=210)),
            yOffset="Group:N",
            x=alt.X("Share:Q", title="Share of spending (%)", axis=alt.Axis(tickCount=4)),
            color=alt.Color(
                "Group:N",
                title=None,
                legend=alt.Legend(orient="top"),
                scale=alt.Scale(domain=["You", "Peers"], range=["#249885", "#879bcc"]),
            ),
            tooltip=["Category", "Group", alt.Tooltip("Share:Q", title="Share (%)", format=".1f")],
        )
    )
    st.altair_chart(chart.properties(height=420), width="stretch")


@st.fragment
def insights_panel(user, month):
    """Render deterministic spending tools for the selected account without calling the model."""
    choice = (
        st.segmented_control(
            "Analysis",
            ["Changes", "Forecast", "What if", "Peers"],
            default="Changes",
            label_visibility="collapsed",
        )
        or "Changes"
    )
    with closing(db.connect(user)) as conn:
        try:
            if choice == "Changes":
                changes(conn, month)
            elif choice == "Forecast":
                forecast(conn)
            elif choice == "What if":
                simulation(conn, month)
            else:
                peers(conn)
        except ValueError as exc:
            st.info(str(exc))
        except (FileNotFoundError, KeyError):
            st.info("Peer profiles are unavailable. Check the segmentation data.")

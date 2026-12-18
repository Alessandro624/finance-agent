"""Account-scoped Streamlit panels for the local finance demo."""

import sqlite3
from contextlib import closing
from datetime import timedelta

import pandas as pd
import streamlit as st

from src import config, memory, skills
from src.agent import Agent
from src.finance import savings
from src.finance.periods import months_between
from src.ingestion.pipeline import add_transaction, ingest_file, prepare
from src.store import db


class DashboardAgent(Agent):
    """Keep chat read-only. Explicit dashboard forms handle account changes and memory writes."""

    def reset(self):
        super().reset()
        self.tools = [t for t in self.tools if t["function"]["name"] != "remember"]
        self.messages[0]["content"] += (
            "\nDashboard chat is read-only. Never claim to have saved changes. "
            "For budgets, direct users to Prepare monthly budget. For goals and contributions, "
            "use Budget & goals. For expenses use Transactions or Record expense. "
            "For statements use Import statement. For preferences use Assistant settings."
        )

    def _execute(self, name, args):
        # Notes are saved through the explicit form. Only packaged skills may be loaded.
        if name == "remember":
            return {"error": "Save a note in Assistant settings."}, False

        if name == "load_skill" and (
            not self.use_skills
            or not isinstance(args, dict)
            or args.get("name") not in [s["name"] for s in skills.index()]
        ):
            return {"error": "Choose a listed skill."}, False
        return super()._execute(name, args)


def notify(message):
    st.session_state["workspace_notice"] = message
    st.rerun()


def statement_files(user):
    root = config.STATEMENTS.resolve()
    return [
        p
        for ext in ("csv", "json")
        if (p := root / f"user_{int(user)}.{ext}").is_file()
        and p.resolve().parent == root
        and not p.is_symlink()
    ]


def import_panel(user):
    files = statement_files(user)
    if not files:
        st.info("No statement available for this account.")
        return

    path = st.selectbox("Account statement", files, format_func=lambda p: p.name, key=f"statement_{user}")
    identity = (user, str(path), path.stat().st_size, path.stat().st_mtime_ns)

    if st.button("Preview statement"):
        st.session_state.statement_preview = identity

    if st.session_state.get("statement_preview") != identity:
        return

    try:
        frame, rejected, count = prepare(path)
        st.caption(f"{count} source rows. First 10 accepted rows before checking the database:")
        st.dataframe(frame[["date", "description", "amount", "category"]].head(10), hide_index=True)

        if st.button("Confirm statement import", type="primary"):
            with closing(db.connect(user)) as conn:
                report = ingest_file(conn, path)

            rejects = dict(report["rejected"])
            duplicates = report["already_present"] + rejects.pop("duplicate_in_file", 0)

            st.session_state.pop("statement_preview", None)
            notify(
                f"{path.name}: {report['rows_read']} read, {report['inserted']} imported, "
                f"{duplicates} duplicates, {sum(rejects.values())} rejected."
            )
    except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
        st.error(str(exc))


def transactions(user, start, end):
    with st.expander("Add purchase or refund"):
        with st.form(f"entry_{user}", clear_on_submit=False):
            kind = st.radio("Entry type", ["Purchase", "Refund"], horizontal=True)
            day = st.date_input("Transaction date", config.TODAY)
            description = st.text_input("Description", max_chars=200)
            amount = st.number_input("Amount (USD)", min_value=0.01, step=0.01)
            category = st.selectbox("Spending category", config.CATEGORIES)

            if st.form_submit_button("Confirm transaction"):
                if not description.strip():
                    st.error("Enter a description.")
                else:
                    with closing(db.connect(user)) as conn:
                        r = add_transaction(
                            conn,
                            str(day),
                            amount if kind == "Purchase" else -amount,
                            category,
                            description.strip(),
                        )

                    if r.get("ok"):
                        st.session_state.saved_month = day
                        notify(f"{kind} saved for {day}.")

                    st.error(r.get("error", "Could not save the transaction."))

    filters = st.multiselect("Filter categories", config.CATEGORIES, key=f"categories_{user}")
    stop = (pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat()
    query = "SELECT date, description, category, amount_cents / 100.0 AS amount_usd FROM transactions WHERE date >= ? AND date < ?"
    params = [start, stop]

    if filters:
        query += " AND category IN (" + ",".join("?" for _ in filters) + ")"
        params.extend(filters)

    with closing(db.connect(user)) as conn:
        rows = pd.read_sql_query(query + " ORDER BY date DESC, id DESC", conn, params=params)

    search = st.text_input(
        "Search descriptions", key=f"ledger_search_{user}", placeholder="Merchant or description"
    )
    if search.strip():
        rows = rows[rows.description.str.contains(search.strip(), case=False, regex=False, na=False)]
    st.caption(
        f"{len(rows)} transactions | Net spending: ${rows.amount_usd.sum():,.2f} | Refunds are negative"
    )
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "amount_usd": st.column_config.NumberColumn("Amount", format="dollar"),
            "date": "Date",
            "category": "Category",
            "description": "Description",
        },
    )


def goals_panel(user, goals):
    with st.expander("Estimate or create a savings goal"):
        name = st.text_input("Goal name", key=f"name_{user}", max_chars=100)
        target = st.number_input(
            "Target (USD)", min_value=0.01, value=1000.0, step=0.01, key=f"target_{user}"
        )
        saved = st.number_input("Already saved (USD)", min_value=0.0, step=0.01, key=f"saved_{user}")
        deadline = st.date_input(
            "Deadline",
            config.TODAY + timedelta(days=365),
            min_value=config.TODAY + timedelta(days=1),
            key=f"deadline_{user}",
        )
        periods = max(1, months_between(config.TODAY, deadline))
        remaining = max(0, db.cents(target) - db.cents(saved))
        st.write(f"Estimated monthly contribution: ${(remaining + periods - 1) // periods / 100:,.2f}")

        if st.button("Confirm new goal", disabled=not name.strip()):
            try:
                with closing(db.connect(user)) as conn:
                    savings.create_goal(conn, name.strip(), target, str(deadline), saved)
                notify("Savings goal created.")
            except (ValueError, sqlite3.Error) as exc:
                st.error(str(exc))

    if goals:
        with st.expander("Add savings contribution"):
            with st.form(f"contribute_{user}", clear_on_submit=True):
                name = st.selectbox("Savings goal", [g["goal"] for g in goals])
                value = st.number_input("Contribution (USD)", min_value=0.01, step=0.01)

                if st.form_submit_button("Confirm contribution"):
                    with closing(db.connect(user)) as conn:
                        savings.add_contribution(conn, name, value)
                    notify(f"Contribution saved to {name}.")


def assistant_settings(user):
    with st.sidebar.expander("Assistant settings"):
        enabled = st.checkbox("Use saved preferences", key=f"mem_{user}")
        guided = st.checkbox("Enable packaged skills", key=f"skill_{user}")

        if enabled:
            st.text(memory.load(user) or "No preferences saved.")

            with st.form(f"note_{user}", clear_on_submit=True):
                note = st.text_input("New preference", max_chars=300)

                if st.form_submit_button("Save preference"):
                    result = memory.remember(user, note)

                    if "error" in result:
                        st.error(result["error"])
                    else:
                        notify("Preference saved.")

        if guided:
            for entry in skills.index():
                st.caption(f"{entry['name']}: {entry['description']}")
    return enabled, guided

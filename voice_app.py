"""Standalone local voice demo."""

import streamlit as st

from src import config
from src.agent import open_user
from src.demo_model import model_options
from src.voice import voice_panel


@st.cache_resource(
    scope="session", max_entries=1, on_release=lambda client: client.close(), show_spinner=False
)
def session_client(account):
    return open_user(account, ingest=False)


st.title("Expense recorder")
users = sorted(int(p.stem[5:]) for p in config.STATEMENTS.glob("user_*.csv") if p.stem[5:].isdigit())

if not users:
    st.error("Missing demo accounts")
    st.stop()

user = st.selectbox("Demo user", users)
voice_panel(user, model_options()[0], session_client)

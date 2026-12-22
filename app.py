"""Point d'entrée : configuration de la page et navigation."""

import os

import streamlit as st

os.environ["ANONYMIZED_TELEMETRY"] = "False"

from src.config import Config  # noqa: E402
from src.ui.style import load_css  # noqa: E402

st.set_page_config(
    page_title=Config.APP_TITLE,
    page_icon=":material/account_balance:",
    layout="wide",
)
load_css()

st.navigation([
    st.Page("views/chat.py", title="Assistant", icon=":material/forum:", default=True),
    st.Page("views/graphe.py", title="Graphe de connaissances", icon=":material/hub:"),
    st.Page("views/documentation.py", title="Documentation", icon=":material/menu_book:"),
]).run()

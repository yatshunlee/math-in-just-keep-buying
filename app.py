"""Streamlit entry point.

Run with:
    conda run -n mlp streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Math in Keep Buying",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

from nav import PAGES

st.navigation(PAGES).run()

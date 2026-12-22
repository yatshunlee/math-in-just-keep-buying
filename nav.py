"""Single source of truth for the Streamlit page registry."""

import streamlit as st

PAGES = [
    st.Page("pages/1_Overview.py", title="Overview", icon="🏠"),
    st.Page("pages/2_Spend_Down.py", title="How much to save", icon="💰"),
    st.Page("pages/3_Earnings.py", title="Salary vs returns", icon="📈"),
    st.Page("pages/4_Backtest.py", title="Rolling backtest", icon="📅"),
    st.Page("pages/5_Methodology.py", title="Methodology", icon="📐"),
]

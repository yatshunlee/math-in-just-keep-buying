import streamlit as st

from nav import PAGES
from ui import page_header

page_header(
    "Math in Keep Buying",
    "An interactive home for the calculations behind the reading notes in `readme.md`.",
)

st.markdown(
    """
    Each page turns one of the original scripts into a configurable calculator and
    shows the formula underneath it. Nothing is hard-coded any more: change an input
    in the sidebar and every number, chart and table updates.
    """
)

st.subheader("Where each calculation lives")
st.dataframe(
    {
        "Original script": [
            "`how_much_to_save.py`",
            "`abc2.py`",
            "`abc.py`",
        ],
        "Dashboard page": [
            "**How much to save**",
            "**Salary vs returns**",
            "**Rolling backtest**",
        ],
        "Question it answers": [
            "How long can a portfolio fund my spending, and how much would I need to stay whole?",
            "When do investment returns overtake my salary?",
            "What range of outcomes has a weighted portfolio produced over every historical holding period, including monthly contributions?",
        ],
    },
    width="stretch",
    hide_index=True,
)

st.subheader("Start here")
col1, col2, col3 = st.columns(3)
with col1:
    st.page_link(
        PAGES[1],
        label="1. Test a spending plan",
    )
    st.caption("Start with 500k, 5% and 500k/year of spending for 40 years.")
with col2:
    st.page_link(
        PAGES[2],
        label="2. Project your earnings",
    )
    st.caption("See salary and investment returns side by side.")
with col3:
    st.page_link(
        PAGES[3],
        label="3. Check history",
    )
    st.caption("Blend instruments by weight, add monthly contributions, and inspect every rolling path.")

st.divider()
st.subheader("Two conventions worth knowing")
st.markdown(
    """
    - **Nominal vs real.** A nominal calculation uses future dollars directly. A
      real calculation keeps spending in today's dollars and uses the Fisher relation
      `r_real = (1 + r_nominal) / (1 + inflation) - 1`. The dashboard shows both
      columns whenever inflation is enabled.
    - **Overlapping windows.** The backtest uses every possible start month, so the
      windows share data and are not independent observations. They are a description
      of history, not a probability distribution.
    """
)

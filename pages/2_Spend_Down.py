import pandas as pd
import streamlit as st

from core.savings import (
    TIMING_LABELS,
    required_portfolio,
    simulate_savings,
    sustainable_spending,
)
from ui import compact_money, currency_selector, explainer, metrics, money, page_header, pct, show_table

page_header(
    "How much do I need to keep buying?",
    "From `how_much_to_save.py`: project a portfolio that funds annual spending, and solve the inverse question.",
)

currency_selector()
st.sidebar.header("Scenario inputs")

real_mode = st.sidebar.radio(
    "Money basis",
    ["Keep purchasing power (inflation-adjusted)", "Nominal only"],
    help="In real mode, spending and contributions are in today's dollars and returns are net of inflation.",
)
inflation = (
    st.sidebar.slider("Inflation rate", 0.0, 10.0, 2.0, 0.1) / 100.0
    if real_mode.startswith("Keep")
    else 0.0
)

initial = st.sidebar.number_input(
    "Starting portfolio", 0.0, 1e11, 500_000.0, step=50_000.0, format="%.0f"
)
spending = st.sidebar.number_input(
    "Annual spending", 0.0, 1e11, 500_000.0, step=10_000.0, format="%.0f"
)
years = st.sidebar.number_input("Horizon (years)", 1, 80, 40)
nominal_return = st.sidebar.slider("Expected nominal return", -5.0, 20.0, 5.0, 0.1) / 100.0
contribution = st.sidebar.number_input(
    "Annual contribution", 0.0, 1e11, 0.0, step=10_000.0, format="%.0f"
)
spending_growth = st.sidebar.slider("Real spending growth / yr", -5.0, 10.0, 0.0, 0.1) / 100.0
contribution_growth = st.sidebar.slider("Real contribution growth / yr", -5.0, 10.0, 0.0, 0.1) / 100.0
timing = st.sidebar.selectbox(
    "When is spending paid?",
    list(TIMING_LABELS.values()),
    index=0,
    help="The original script withdraws once before year 1, then at each year end.",
)
timing_key = next(key for key, label in TIMING_LABELS.items() if label == timing)

result = simulate_savings(
    initial,
    spending,
    nominal_return,
    years,
    inflation=inflation,
    timing=timing_key,
    contribution=contribution,
    contribution_growth=contribution_growth,
    spending_growth=spending_growth,
)
required = required_portfolio(
    spending,
    nominal_return,
    years,
    target_end_balance=initial,
    timing=timing_key,
    inflation=inflation,
)
sustainable = max(
    0.0,
    sustainable_spending(
        initial,
        nominal_return,
        years,
        target_end_balance=initial,
        timing=timing_key,
        inflation=inflation,
    ),
)

st.subheader("Result")
metrics(
    [
        ("Ending balance", compact_money(result.ending_balance), money(result.ending_balance)),
        ("Needed to finish whole", compact_money(required), money(required)),
        ("Shortfall / surplus", compact_money(initial - required), money(initial - required)),
        ("Sustainable annual spend", compact_money(sustainable), money(sustainable)),
    ]
)
st.caption(
    f"All figures above are in {result.valuation_label}. "
    + (
        f"At {pct(inflation)} inflation, the final nominal balance is "
        f"{money(result.schedule.iloc[-1]['balance_nominal'])}."
        if inflation
        else "No inflation is applied in nominal mode."
    )
)

if result.ending_balance <= 0:
    st.warning(
        f"The portfolio runs out in year {int(result.schedule.loc[result.schedule['balance'] <= 0, 'year'].iloc[0])} "
        "under these assumptions."
    )

left, right = st.columns(2)
with left:
    st.markdown("**Portfolio balance**")
    chart_columns = ["balance"]
    if inflation:
        chart_columns.append("balance_nominal")
    st.line_chart(
        result.schedule.set_index("year")[chart_columns],
        height=320,
        width="stretch",
    )
with right:
    st.markdown("**Annual cash flows**")
    st.bar_chart(
        result.schedule.set_index("year")[["spending", "contribution"]],
        height=320,
        width="stretch",
    )

with st.expander("Year-by-year schedule"):
    columns = ["year", "spending", "contribution", "growth", "balance"]
    formatters = {column: "money" for column in columns[1:]}
    if inflation:
        columns.append("balance_nominal")
        formatters["balance_nominal"] = "money"
    show_table(result.schedule[columns], "savings_schedule.csv", formatters)

with st.expander("Sensitivity: ending balance by return and inflation"):
    rows = []
    for delta_return in (-0.02, 0.0, 0.02):
        for delta_inflation in (-0.01, 0.0, 0.01):
            scenario = simulate_savings(
                initial,
                spending,
                max(-0.99, nominal_return + delta_return),
                years,
                inflation=max(0.0, inflation + delta_inflation),
                timing=timing_key,
                contribution=contribution,
                contribution_growth=contribution_growth,
                spending_growth=spending_growth,
            )
            rows.append(
                {
                    "return": nominal_return + delta_return,
                    "inflation": max(0.0, inflation + delta_inflation),
                    "ending": scenario.ending_balance,
                }
            )
    pivot = pd.DataFrame(rows).pivot(index="return", columns="inflation", values="ending")
    pivot.index = [pct(value) for value in pivot.index]
    pivot.columns = [pct(value) for value in pivot.columns]
    st.dataframe(pivot.map(money), width="stretch")

explainer(
    "How this calculation works",
    r"""
    **Step 1 — convert the return if inflation is on.**

    $$
    r_{\text{real}} = \frac{1 + r_{\text{nominal}}}{1 + i} - 1
    $$

    Spending is held constant in today's dollars and grows only by the optional
    *real spending growth* slider. The nominal columns multiply today's dollars by
    $(1+i)^t$ so you can see the actual cheque you would write in year $t$.

    **Step 2 — roll the balance forward.** With $q = 1+r$, for each year $t$:

    $$
    B_t = B_{t-1}\,q + C_t - S_t
    $$

    The contribution $C_t$ is added *after* growth, so it does not earn a return in
    its first year. The selected spending timing decides whether $S_t$ is removed
    before or after the growth step. "Original script" reproduces
    `how_much_to_save.py`: one withdrawal before year 1, then one at each year end.

    **Step 3 — solve for the starting amount.** For constant spending $S$, no
    contributions and a target ending balance $T$:

    $$
    B_n = B_0 q^n - S\,\frac{q^n - 1}{r}
    \quad\Longrightarrow\quad
    B_0^{\text{needed}} = \frac{T + S\,(q^n-1)/r}{q^n}
    $$

    The original-script timing adds one extra upfront $S$. Setting $T = B_0$ answers
    "how much do I need so the portfolio is unchanged after $n$ years?". The
    *sustainable annual spend* metric is the same equation solved for $S$ instead.
    """,
)

st.caption("Source: `how_much_to_save.py`. Edit inputs in the sidebar; no files are modified.")

import altair as alt
import streamlit as st

from core.earnings import simulate_earnings
from ui import currency_selector, explainer, metrics, money, page_header, pct, show_table

page_header(
    "Salary vs investment returns",
    "From `abc2.py`: project annual job income, investment gains and the portfolio they build.",
)

currency_selector()
st.sidebar.header("Projection inputs")

start_year = st.sidebar.number_input("First year", 2000, 2100, 2027)
years = st.sidebar.number_input("Years to project", 1, 60, 10)
salary = st.sidebar.number_input(
    "Starting annual salary", 0.0, 1e11, 500_000.0, step=10_000.0, format="%.0f"
)
salary_growth = st.sidebar.slider("Salary growth / yr", -5.0, 20.0, 0.0, 0.1) / 100.0
starting_portfolio = st.sidebar.number_input(
    "Starting portfolio", 0.0, 1e11, 100_000.0, step=10_000.0, format="%.0f"
)
contribution = st.sidebar.number_input(
    "Annual contribution", 0.0, 1e11, 100_000.0, step=10_000.0, format="%.0f"
)
contribution_growth = st.sidebar.slider("Contribution growth / yr", -5.0, 20.0, 0.0, 0.1) / 100.0
insurance = st.sidebar.number_input(
    "Annual insurance premium", 0.0, 1e11, 0.0, step=10_000.0, format="%.0f"
)
insurance_growth = st.sidebar.slider("Insurance growth / yr", -5.0, 20.0, 0.0, 0.1) / 100.0
return_rate = st.sidebar.slider("Expected nominal return", -5.0, 20.0, 7.0, 0.1) / 100.0
inflation = st.sidebar.slider("Inflation rate", 0.0, 10.0, 0.0, 0.1) / 100.0

result = simulate_earnings(
    start_year=start_year,
    years=years,
    annual_salary=salary,
    salary_growth=salary_growth,
    starting_portfolio=starting_portfolio,
    annual_contribution=contribution,
    contribution_growth=contribution_growth,
    annual_insurance=insurance,
    insurance_growth=insurance_growth,
    return_rate=return_rate,
    inflation=inflation,
)

st.subheader("Result")
first = result.schedule.iloc[0]
metrics(
    [
        ("Total salary", money(result.total_job_income)),
        ("Total take-home", money(result.total_take_home)),
        ("Total insurance", money(result.total_insurance)),
        ("Total investment return", money(result.total_investment_return)),
        ("Ending portfolio", money(result.ending_portfolio)),
        ("Year-1 take-home", money(float(first["take_home"]))),
        ("Year-1 savings rate", pct(float(first["savings_rate"]))),
        ("Returns overtake salary", str(result.crossover_year or "never")),
    ]
)
st.caption(
    (
        f"Amounts are in {result.valuation_label}. "
        if inflation
        else "Amounts are nominal; set inflation above 0 to see purchasing-power values. "
    )
    + "Contribution and insurance are assumed to come out of salary: "
    "take-home = salary − contribution − insurance. "
    "The salary bar is split into take-home, contribution and insurance, so the "
    "overlap is shown once and nothing is counted twice."
)

negative = result.schedule.loc[result.schedule["take_home"] < 0]
if not negative.empty:
    st.warning(
        f"Contribution plus insurance exceeds salary from {int(negative.iloc[0]['year'])}. "
        "The shortfall is implicitly funded from other money, which this model does not track."
    )

long = result.schedule.melt(
    id_vars=["year", "salary"],
    value_vars=["take_home", "contribution", "insurance", "investment_return"],
    var_name="component",
    value_name="amount",
)
long["component"] = long["component"].map(
    {
        "take_home": "Take-home pay",
        "contribution": "Contribution (from salary)",
        "insurance": "Insurance premium",
        "investment_return": "Investment return",
    }
)
component_order = [
    "Take-home pay",
    "Contribution (from salary)",
    "Insurance premium",
    "Investment return",
]
income_chart = (
    alt.Chart(long)
    .mark_bar()
    .encode(
        x=alt.X("year:O", title="Year", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("amount:Q", title=f"Annual income ({st.session_state.get('currency', 'HK$')})", stack=True),
        color=alt.Color(
            "component:N",
            title=None,
            sort=component_order,
            scale=alt.Scale(
                domain=component_order,
                range=["#2b5c8f", "#f0a202", "#d62728", "#2ca02c"],
            ),
        ),
        tooltip=[
            alt.Tooltip("year:O", title="Year"),
            alt.Tooltip("salary:Q", title="Full salary", format=",.0f"),
            alt.Tooltip("component:N", title="Component"),
            alt.Tooltip("amount:Q", title="Amount", format=",.0f"),
        ],
    )
    .properties(height=340)
)
st.altair_chart(income_chart, width="stretch")
st.caption(
    "Bar height = take-home + contribution + insurance + investment return "
    "= salary + investment return."
)

st.markdown("**Portfolio balance**")
st.line_chart(
    result.schedule.set_index("year")[
        ["ending_portfolio"] + (["ending_portfolio_nominal"] if inflation else [])
    ],
    height=280,
    width="stretch",
)

with st.expander("Year-by-year projection"):
    columns = [
        "year",
        "salary",
        "take_home",
        "contribution",
        "insurance",
        "savings_rate",
        "deductions_rate",
        "investment_return",
        "total_income",
        "ending_portfolio",
    ]
    rate_columns = {"savings_rate", "deductions_rate"}
    formatters = {
        column: "money" for column in columns if column not in {"year"} | rate_columns
    }
    formatters.update({column: "pct" for column in rate_columns})
    if inflation:
        columns += ["take_home_nominal", "insurance_nominal", "ending_portfolio_nominal"]
        formatters.update(
            {
                "take_home_nominal": "money",
                "insurance_nominal": "money",
                "ending_portfolio_nominal": "money",
            }
        )
    show_table(result.schedule[columns], "earnings_projection.csv", formatters)

explainer(
    "How this calculation works",
    r"""
    For year $t$ (starting at $t=0$), with $r$ the real return when inflation is on:

    $$
    \text{salary}_t = S_0 (1+g_s)^t,\qquad
    \text{contribution}_t = C_0 (1+g_c)^t
    $$

    Contributions and insurance premiums are slices of salary, not extra income:

    $$
    \text{take-home}_t = \text{salary}_t - \text{contribution}_t - \text{insurance}_t
    $$

    $$
    \text{savings rate}_t = \frac{\text{contribution}_t}{\text{salary}_t},
    \qquad
    \text{deductions rate}_t = \frac{\text{contribution}_t + \text{insurance}_t}{\text{salary}_t}
    $$

    $$
    \text{return}_t = B_{t-1} r,\qquad
    B_t = B_{t-1} + \text{return}_t + \text{contribution}_t
    $$

    So the stacked bar totals $\text{take-home} + \text{contribution} +
    \text{insurance} + \text{return} = \text{salary} + \text{return}$. Salary is
    **earned**, not deposited in full into the portfolio; only the contribution
    slice is invested, and insurance is a pure expense. That is why there is no
    double counting.

    Other things to keep in mind:

    - Contributions arrive at year end, so they only start earning returns in the
      following year.
    - If contributions plus insurance grow faster than salary, take-home can turn
      negative; the dashboard flags this because the shortfall must come from
      somewhere outside the model.
    - *Returns overtake salary* is the first year where $\text{return}_t > \text{salary}_t$.
      It is a comparison of annual flows, not of lifetime totals.
    - With inflation $i>0$, salary, contributions and the portfolio are shown in
      today's dollars; `*_nominal` columns multiply by $(1+i)^t$ for the actual
      future amounts.
    """,
)

st.caption("Source: `abc2.py` (the original plot is replaced with interactive Altair charts).")

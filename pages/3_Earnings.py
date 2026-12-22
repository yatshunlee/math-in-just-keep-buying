import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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

currency = st.session_state.get("currency", "HK$")
schedule = result.schedule
years_x = schedule["year"].astype(str).tolist()


def compact_money(value: float) -> str:
    """Short bar labels that stay readable when amounts reach millions."""
    sign = "-" if value < 0 else ""
    amount = abs(value)
    for suffix, divisor in [("B", 1e9), ("M", 1e6), ("k", 1e3)]:
        if amount >= divisor:
            number = f"{amount / divisor:,.1f}".rstrip("0").rstrip(".")
            return f"{sign}{currency}{number}{suffix}"
    return f"{sign}{currency}{amount:,.0f}"


st.subheader("Annual income breakdown")
label_mode = st.selectbox(
    "Value labels",
    ["Totals", "Segments", "Off"],
    index=0,
    key="earnings_label_mode",
)

salary_segments = [
    ("take_home", "Take-home pay", "#2b5c8f"),
    ("contribution", "Contribution (from salary)", "#f0a202"),
    ("insurance", "Insurance premium", "#d62728"),
]
max_total = float(np.nanmax(np.abs(schedule["salary"] + schedule["investment_return"]))) or 1.0

income_fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.74, 0.26],
)
for column, name, color in salary_segments:
    values = schedule[column].to_numpy(dtype=float)
    segment_text = (
        [compact_money(v) if abs(v) >= max_total * 0.05 else "" for v in values]
        if label_mode == "Segments"
        else None
    )
    income_fig.add_trace(
        go.Bar(
            x=years_x,
            y=values,
            name=name,
            offsetgroup="salary",
            marker_color=color,
            text=segment_text,
            textposition="inside",
            insidetextanchor="middle",
            cliponaxis=False,
            hovertemplate=f"{name}<br>" + currency + "%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

return_values = schedule["investment_return"].to_numpy(dtype=float)
return_text = (
    [compact_money(v) for v in return_values] if label_mode in {"Totals", "Segments"} else None
)
income_fig.add_trace(
    go.Bar(
        x=years_x,
        y=return_values,
        name="Investment return",
        offsetgroup="return",
        marker_color="#2ca02c",
        text=return_text,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="Investment return<br>" + currency + "%{y:,.0f}<extra></extra>",
    ),
    row=1,
    col=1,
)

if label_mode == "Totals":
    for year_label, salary_value in zip(years_x, schedule["salary"]):
        income_fig.add_annotation(
            x=year_label,
            y=float(salary_value),
            xshift=-20,
            yshift=-4 if salary_value >= 0 else 4,
            text=compact_money(float(salary_value)),
            showarrow=False,
            font=dict(color="#1d3f63", size=11),
            xanchor="center",
            yanchor="bottom" if salary_value >= 0 else "top",
        )

salary_safe = schedule["salary"].replace(0, np.nan)
ratio = schedule["investment_return"] / salary_safe * 100.0
ratio_text = [f"{v:.0f}%" for v in ratio] if len(schedule) <= 15 else None
income_fig.add_trace(
    go.Scatter(
        x=years_x,
        y=ratio,
        mode="lines+markers",
        name="Return ÷ salary",
        line=dict(color="#7f3c8d", width=2.5),
        marker=dict(size=6),
        text=ratio_text,
        textposition="top center",
        hovertemplate="%{x}<br>Return / salary: %{y:,.1f}%<extra></extra>",
    ),
    row=2,
    col=1,
)
income_fig.add_hline(y=100, line_color="#7f3c8d", line_dash="dash", line_width=1.2, row=2, col=1)

income_fig.update_layout(
    barmode="stack",
    bargap=0.22,
    bargroupgap=0.06,
    height=600,
    margin=dict(l=20, r=20, t=40, b=20),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
income_fig.update_yaxes(
    title_text=f"Annual amount ({currency})",
    tickprefix=currency,
    separatethousands=True,
    row=1,
    col=1,
)
income_fig.update_yaxes(title_text="Return ÷ salary (%)", row=2, col=1)
income_fig.update_xaxes(title_text="Year", row=2, col=1, showgrid=False)
st.plotly_chart(income_fig, width="stretch")
st.caption(
    "Salary is stacked as take-home + contribution + insurance; the green bar beside it is "
    "investment return. Total annual income = salary + investment return. "
    "Hover any bar for exact amounts."
)

st.markdown("**Portfolio balance**")
portfolio_fig = go.Figure()
portfolio_fig.add_trace(
    go.Scatter(
        x=years_x,
        y=schedule["ending_portfolio"],
        mode="lines+markers",
        name=f"Portfolio ({result.valuation_label})",
        line=dict(color="#1f4e78", width=2.8),
        marker=dict(size=6),
        hovertemplate="%{x}<br>" + currency + "%{y:,.0f}<extra></extra>",
    )
)
if inflation:
    portfolio_fig.add_trace(
        go.Scatter(
            x=years_x,
            y=schedule["ending_portfolio_nominal"],
            mode="lines",
            name="Nominal (future dollars)",
            line=dict(color="#f0a202", width=2, dash="dash"),
            hovertemplate="%{x}<br>" + currency + "%{y:,.0f}<extra></extra>",
        )
    )
portfolio_fig.add_annotation(
    x=years_x[-1],
    y=float(schedule["ending_portfolio"].iloc[-1]),
    text=compact_money(float(schedule["ending_portfolio"].iloc[-1])),
    showarrow=False,
    xanchor="right",
    yanchor="bottom",
    yshift=8,
    font=dict(color="#1f4e78", size=12),
)
portfolio_fig.update_layout(
    height=320,
    margin=dict(l=20, r=20, t=20, b=20),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
portfolio_fig.update_yaxes(
    title_text=f"Portfolio value ({currency})",
    tickprefix=currency,
    separatethousands=True,
)
portfolio_fig.update_xaxes(title_text="Year")
st.plotly_chart(portfolio_fig, width="stretch")

visible_columns = [
    "year",
    "salary",
    "take_home",
    "contribution",
    "insurance",
    "investment_return",
    "ending_portfolio",
]
visible_table = schedule[visible_columns].copy()
for column in visible_columns[1:]:
    visible_table[column] = visible_table[column].map(money)
st.markdown("**Year-by-year numbers**")
st.dataframe(visible_table, hide_index=True, width="stretch")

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

st.caption("Source: `abc2.py` (the original plot is replaced with interactive Plotly charts).")

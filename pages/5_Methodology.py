import streamlit as st

from nav import PAGES
from ui import page_header

page_header(
    "Methodology",
    "One-page reference for every formula used in the dashboard, and how it relates to the original scripts.",
)

st.subheader("Shared conventions")
st.markdown(
    r"""
    - **Nominal dollars** are the actual amounts paid in a future year.
    - **Real dollars** (today's purchasing power) are used when inflation > 0.
      The conversion is exact, not the approximation $r - i$:
      $$r_{\text{real}} = \frac{1+r_{\text{nominal}}}{1+i} - 1$$
    - A contribution made at year end does not earn a return until the next year.
    - The dashboard never edits the original `.py` files; each page calls a
      reusable function in `core/`.
    """
)

st.subheader("1. Spending down a portfolio")
st.code(
    """
q = 1 + r_real

# roll forward one year
balance = balance * q + contribution - spending

# closed form for constant spending, no contributions
annuity = (q**years - 1) / r_real          # spend at year end
# spend at year start: annuity *= q
# original script (upfront + year end): annuity = q**years + annuity

needed = (target + spending * annuity) / q**years
sustainable_spending = (portfolio * q**years - target) / annuity
""",
    language="python",
)
st.markdown(
    """
    `core/savings.py` also supports spending at the start of the year and the
    original script's mixed convention (one upfront withdrawal, then year-end
    withdrawals). The sensitivity table re-runs the same engine with nearby
    return and inflation assumptions.
    """
)

st.subheader("2. Salary versus investment returns")
st.code(
    """
salary_t       = salary_0       * (1 + salary_growth)**t
contribution_t = contribution_0 * (1 + contribution_growth)**t
insurance_t    = insurance_0    * (1 + insurance_growth)**t
take_home_t    = salary_t - contribution_t - insurance_t
savings_rate_t = contribution_t / salary_t
return_t       = portfolio_{t-1} * r_real
portfolio_t    = portfolio_{t-1} + return_t + contribution_t
""",
    language="python",
)
st.markdown(
    """
    `core/earnings.py` keeps salary and contribution growth in the same basis as
    the return. Contributions and insurance premiums are funded from salary, so
    `take_home = salary - contribution - insurance` and the chart splits the
    salary bar accordingly:
    `take_home + contribution + insurance + return = salary + return`. Salary is
    earned income, not deposited in full into the portfolio -- only
    `annual_contribution` is invested and insurance is a pure expense, so no
    dollar is counted twice.
    """
)

st.subheader("3. Weighted portfolio rolling windows")
st.code(
    """
# build one wealth index from aligned monthly adjusted closes
# monthly rebalance: r_portfolio = sum(weight_i * return_i)
# buy and hold:      wealth = sum(weight_i * price_i / price_i[0])

for start in range(len(wealth_index) - months):
    values = wealth_index.iloc[start : start + months + 1]
    balance = initial_capital
    for month in range(1, months + 1):
        balance = balance * values[month] / values[month - 1]
        balance += monthly_contribution   # end-of-month case
    ending_values.append(balance)
    investment_cagrs.append((values[-1] / values[0])**(1 / years) - 1)
""",
    language="python",
)
st.markdown(
    """
    `core/backtest.py` combines any number of tickers with normalized weights,
    then runs every overlapping window with an initial capital and an optional
    fixed monthly contribution. Profit is ending value minus initial capital
    minus all contributions; investment CAGR excludes the contributions entirely.
    Percentile bands are computed point by point, so a band is not the path of any
    single real investment. Overlapping windows share observations and should not
    be read as independent probabilities.
    """
)

st.subheader("Original files")
st.markdown(
    """
    | File | Role |
    | --- | --- |
    | `how_much_to_save.py` | Interactive CLI for one nominal spending path |
    | `abc2.py` | Hard-coded salary/return projection with a Matplotlib chart |
    | `abc.py` | Hard-coded rolling-window backtest with a Matplotlib chart |
    | `calculator.ipynb` | Empty placeholder notebook |
    | `core/` | Pure calculation functions shared by the dashboard |
    | `pages/` | Streamlit pages with their own sidebar controls |
    | `ui.py` | Formatting and table helpers |
    """
)

st.page_link(PAGES[1], label="Open the spending calculator")

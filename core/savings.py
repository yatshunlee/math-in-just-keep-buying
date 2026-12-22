"""Math behind the "how much do I need to keep buying?" question.

All amounts are expressed in *valuation dollars*: today's dollars when an
inflation rate is supplied, and nominal dollars otherwise. The `*_nominal`
columns convert back to actual future dollars when inflation is on.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

TIMING_LABELS = {
    "original": "Original script (upfront spend, then year-end spends)",
    "beginning": "Spend at the start of every year",
    "end": "Spend at the end of every year",
}


@dataclass(frozen=True)
class SavingsResult:
    schedule: pd.DataFrame
    ending_balance: float
    total_spent: float
    total_contributed: float
    valuation_label: str


def real_return(nominal_return: float, inflation: float = 0.0) -> float:
    """Fisher relation: exact conversion from nominal to real return."""
    return (1.0 + nominal_return) / (1.0 + inflation) - 1.0


def _annuity_factor(years: int, rate: float, timing: str) -> float:
    """Future-value factor that multiplies constant spending at time n.

    - ``end``: payments at t=1..n -> (q^n - 1) / r
    - ``beginning``: payments at t=0..n-1 -> q * (q^n - 1) / r
    - ``original``: an upfront payment at t=0 plus payments at t=1..n
    """
    q = 1.0 + rate
    geometric = float(years)
    if abs(rate) > 1e-10:
        geometric = (q**years - 1.0) / rate
    if timing == "beginning":
        return q * geometric
    if timing == "original":
        return q**years + geometric
    return geometric


def required_portfolio(
    annual_spending: float,
    annual_return: float,
    years: int,
    target_end_balance: float = 0.0,
    timing: str = "end",
    inflation: float = 0.0,
) -> float:
    """Starting portfolio needed to make spending last through `years`.

    Returns the amount in valuation dollars (today's dollars if inflation > 0).
    """
    rate = real_return(annual_return, inflation) if inflation else annual_return
    q = 1.0 + rate
    annuity = _annuity_factor(years, rate, timing)
    return float((target_end_balance + annual_spending * annuity) / q**years)


def sustainable_spending(
    portfolio: float,
    annual_return: float,
    years: int,
    target_end_balance: float = 0.0,
    timing: str = "end",
    inflation: float = 0.0,
) -> float:
    """Inverse question: how much can a given portfolio pay out each year?"""
    rate = real_return(annual_return, inflation) if inflation else annual_return
    q = 1.0 + rate
    annuity = _annuity_factor(years, rate, timing)
    numerator = portfolio * q**years - target_end_balance
    denominator = annuity
    if denominator <= 0:
        return float("nan")
    return float(numerator / denominator)


def simulate_savings(
    initial_portfolio: float,
    annual_spending: float,
    annual_return: float,
    years: int,
    *,
    inflation: float = 0.0,
    timing: str = "end",
    contribution: float = 0.0,
    contribution_growth: float = 0.0,
    spending_growth: float = 0.0,
) -> SavingsResult:
    """Year-by-year portfolio path with spending, growth and contributions."""
    if years < 1:
        raise ValueError("years must be at least 1")
    if timing not in TIMING_LABELS:
        raise ValueError(f"Unknown spending timing: {timing}")

    rate = real_return(annual_return, inflation) if inflation else annual_return
    q = 1.0 + rate
    balance = float(initial_portfolio)
    cumulative_spending = 0.0
    rows: list[dict[str, float]] = []

    if timing == "original":
        # The original script withdraws once before the loop starts.
        cumulative_spending += annual_spending
        rows.append(
            {
                "year": 0,
                "spending": annual_spending,
                "contribution": 0.0,
                "growth": 0.0,
                "balance": balance - annual_spending,
                "cumulative_spending": cumulative_spending,
            }
        )
        balance -= annual_spending
    else:
        rows.append(
            {
                "year": 0,
                "spending": 0.0,
                "contribution": 0.0,
                "growth": 0.0,
                "balance": balance,
                "cumulative_spending": 0.0,
            }
        )

    for year in range(1, years + 1):
        spending = annual_spending * (1.0 + spending_growth) ** year
        added = contribution * (1.0 + contribution_growth) ** year

        if timing == "beginning":
            balance -= spending
            cumulative_spending += spending
            before_growth = balance
            balance *= q
            growth = balance - before_growth
            balance += added
        else:
            before_growth = balance
            balance *= q
            growth = balance - before_growth
            balance += added
            balance -= spending
            cumulative_spending += spending

        rows.append(
            {
                "year": year,
                "spending": spending,
                "contribution": added,
                "growth": growth,
                "balance": balance,
                "cumulative_spending": cumulative_spending,
            }
        )

    schedule = pd.DataFrame(rows)
    if inflation:
        discount = (1.0 + inflation) ** schedule["year"]
        for column in ("spending", "contribution", "growth", "balance", "cumulative_spending"):
            schedule[f"{column}_nominal"] = schedule[column] * discount
    else:
        for column in ("spending", "contribution", "growth", "balance", "cumulative_spending"):
            schedule[f"{column}_nominal"] = schedule[column]

    return SavingsResult(
        schedule=schedule,
        ending_balance=float(balance),
        total_spent=float(cumulative_spending),
        total_contributed=float(schedule["contribution"].sum()),
        valuation_label="today's dollars" if inflation else "nominal dollars",
    )

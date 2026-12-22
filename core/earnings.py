"""Earnings model from abc2.py: salary versus investment returns."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .savings import real_return


@dataclass(frozen=True)
class EarningsResult:
    schedule: pd.DataFrame
    total_job_income: float
    total_take_home: float
    total_insurance: float
    total_investment_return: float
    ending_portfolio: float
    crossover_year: int | None
    valuation_label: str


def simulate_earnings(
    start_year: int = 2027,
    years: int = 10,
    annual_salary: float = 500_000,
    salary_growth: float = 0.0,
    starting_portfolio: float = 100_000,
    annual_contribution: float = 100_000,
    contribution_growth: float = 0.0,
    annual_insurance: float = 0.0,
    insurance_growth: float = 0.0,
    return_rate: float = 0.07,
    inflation: float = 0.0,
) -> EarningsResult:
    """Project income and portfolio, keeping salary/contribution purchasing power.

    Contributions and insurance premiums are assumed to be funded from salary:
    ``take_home = salary - contribution - insurance``. Salary, contributions and
    premiums are applied at year end, matching the original script. Returns are
    computed on the balance carried into the year.
    """
    if years < 1:
        raise ValueError("years must be at least 1")

    rate = real_return(return_rate, inflation) if inflation else return_rate
    balance = float(starting_portfolio)
    rows: list[dict[str, float | int]] = []

    for index in range(years):
        year = start_year + index
        salary = float(annual_salary) * (1.0 + salary_growth) ** index
        contribution = float(annual_contribution) * (1.0 + contribution_growth) ** index
        insurance = float(annual_insurance) * (1.0 + insurance_growth) ** index
        investment_return = balance * rate
        balance = balance + investment_return + contribution

        take_home = salary - contribution - insurance
        rows.append(
            {
                "year": year,
                "salary": salary,
                "take_home": take_home,
                "contribution": contribution,
                "insurance": insurance,
                "savings_rate": contribution / salary if salary else float("nan"),
                "deductions_rate": (contribution + insurance) / salary if salary else float("nan"),
                "investment_return": investment_return,
                "total_income": salary + investment_return,
                "ending_portfolio": balance,
            }
        )

    schedule = pd.DataFrame(rows)
    if inflation:
        discount = (1.0 + inflation) ** (schedule.index + 1)
        for column in (
            "salary",
            "take_home",
            "contribution",
            "insurance",
            "investment_return",
            "total_income",
            "ending_portfolio",
        ):
            schedule[f"{column}_nominal"] = schedule[column] * discount
    else:
        for column in (
            "salary",
            "take_home",
            "contribution",
            "insurance",
            "investment_return",
            "total_income",
            "ending_portfolio",
        ):
            schedule[f"{column}_nominal"] = schedule[column]

    crossover = schedule.loc[schedule["investment_return"] > schedule["salary"], "year"]
    return EarningsResult(
        schedule=schedule,
        total_job_income=float(schedule["salary"].sum()),
        total_take_home=float(schedule["take_home"].sum()),
        total_insurance=float(schedule["insurance"].sum()),
        total_investment_return=float(schedule["investment_return"].sum()),
        ending_portfolio=float(balance),
        crossover_year=int(crossover.iloc[0]) if not crossover.empty else None,
        valuation_label="today's dollars" if inflation else "nominal dollars",
    )

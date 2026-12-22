import matplotlib.pyplot as plt

def simulate_earnings():
    years = []
    job_incomes = []
    inv_returns = []
    total_earnings = []
    ending_portfolios = []

    portfolio = STARTING_PORTFOLIO
    salary = ANNUAL_SALARY

    print(
        f"{'Year':<6} | {'Job Income':>14} | {'Inv. Return':>14} | "
        f"{'Total Earned':>14} | {'End Portfolio':>15}"
    )
    print("-" * 74)

    for i in range(YEARS):
        year = START_YEAR + i
        investment_return = portfolio * RETURN_RATE
        total_yearly = salary + investment_return
        portfolio = portfolio + investment_return + ANNUAL_CONTRIBUTION

        years.append(str(year))
        job_incomes.append(salary)
        inv_returns.append(investment_return)
        total_earnings.append(total_yearly)
        ending_portfolios.append(portfolio)

        print(
            f"{year:<6} | "
            f"{CURRENCY}{salary:>11,.2f} | "
            f"{CURRENCY}{investment_return:>11,.2f} | "
            f"{CURRENCY}{total_yearly:>11,.2f} | "
            f"{CURRENCY}{portfolio:>12,.2f}"
        )

        salary *= (1 + SALARY_GROWTH_RATE)

    return years, job_incomes, inv_returns, ending_portfolios


def plot_earnings(years, job_incomes, inv_returns):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(years, job_incomes, label="Job Income", color="#2b5c8f")
    ax.bar(
        years,
        inv_returns,
        bottom=job_incomes,
        label="Investment Return",
        color="#2ca02c",
    )

    ax.set_title(
        f"Annual Income: Job Salary vs. Investment Return ({CURRENCY})",
        fontsize=13,
        pad=14,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(f"Annual Income ({CURRENCY})")
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{CURRENCY}{x / 1000:,.0f}K")
    )
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    plt.show()

# --- Configuration (Edit these values) ---
START_YEAR = 2027
YEARS = 10
ANNUAL_SALARY = 500_000        # Starting annual job income
SALARY_GROWTH_RATE = 0.00      # Annual raise (e.g., 0.03 for 3%)
STARTING_PORTFOLIO = 100_000   # Initial invested balance
ANNUAL_CONTRIBUTION = 100_000  # Amount added at the end of each year
RETURN_RATE = 0.07             # Expected annual investment return (7%)
CURRENCY = "HK$"


if __name__ == "__main__":
    yrs, salaries, returns, _ = simulate_earnings()
    plot_earnings(yrs, salaries, returns)

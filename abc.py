import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# --- Configuration ---
INITIAL_CAPITAL = 100_000      # Starting lump sum (e.g., $100k or HK$100k)
HORIZON_YEARS = 10             # Rolling window length in years
MONTHS = HORIZON_YEARS * 12

# Popular instruments mapped to Yahoo Finance tickers
INSTRUMENTS = {
    "1": ("S&P 500 (SPY)", "SPY"),
    "2": ("Nasdaq 100 (QQQ)", "QQQ"),
    "3": ("MSCI World (URTH)", "URTH"),
    "4": ("Hang Seng Index ETF (2800.HK)", "2800.HK"),
    "5": ("US Total Bond Market (BND)", "BND"),
    "6": ("Short-Term US Treasury (VGSH)", "VGSH"),
    "7": ("Gold (GLD)", "GLD"),
    "8": ("Custom Ticker", None),
}


def choose_instrument():
    print("\nSelect an instrument to backtest:")
    for key, (label, _) in INSTRUMENTS.items():
        print(f"  {key}. {label}")

    choice = input("\nEnter choice (1-8): ").strip()
    if choice not in INSTRUMENTS:
        print("Invalid choice. Defaulting to Gold (GLD).")
        return "Gold (GLD)", "GLD"

    label, ticker_symbol = INSTRUMENTS[choice]
    if ticker_symbol is None:
        custom = input("Enter Yahoo Finance ticker (e.g., IAU, 2840.HK, VTI): ").strip().upper()
        return f"Custom ({custom})", custom
    return label, ticker_symbol


def fetch_monthly_prices(ticker_symbol):
    print(f"\nDownloading full historical data for {ticker_symbol}...")
    df = yf.download(ticker_symbol, period="max", interval="1mo", auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker_symbol}'.")

    # Handle single vs multi-index column format in newer yfinance versions
    close = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
    close = close.dropna()
    return close


def build_rolling_windows(prices, months=MONTHS, initial_capital=INITIAL_CAPITAL):
    if len(prices) <= months:
        raise ValueError(
            f"Not enough history ({len(prices)} months) for a {months // 12}-year rolling backtest."
        )

    windows = []
    dates = []
    final_values = []

    for start_idx in range(len(prices) - months):
        segment = prices.iloc[start_idx : start_idx + months + 1]
        # Normalize to initial_capital at month 0
        wealth_path = initial_capital * (segment.values / segment.values[0])
        windows.append(wealth_path)
        dates.append(segment.index[0].strftime("%Y-%m"))
        final_values.append(wealth_path[-1])

    return np.array(windows), dates, np.array(final_values)


def summarize_and_plot(label, ticker_symbol, windows, start_dates, final_values):
    best_idx = int(np.argmax(final_values))
    worst_idx = int(np.argmin(final_values))
    median_val = float(np.median(final_values))
    p10_val = float(np.percentile(final_values, 10))
    p90_val = float(np.percentile(final_values, 90))

    cagr = (final_values / INITIAL_CAPITAL) ** (1 / HORIZON_YEARS) - 1

    print(f"\n=== {label} ({ticker_symbol}) — {HORIZON_YEARS}-Year Rolling Backtest ===")
    print(f"Total 10-Year Windows Tested : {len(windows)} ({start_dates[0]} to {start_dates[-1]})")
    print(f"Initial Investment           : ${INITIAL_CAPITAL:,.0f}")
    print(f"Best 10-Yr Ending Wealth     : ${final_values[best_idx]:,.0f} (Started {start_dates[best_idx]}, CAGR: {cagr[best_idx]*100:.2f}%)")
    print(f"90th Percentile Wealth       : ${p90_val:,.0f}")
    print(f"Median Ending Wealth         : ${median_val:,.0f} (Median CAGR: {np.median(cagr)*100:.2f}%)")
    print(f"10th Percentile Wealth       : ${p10_val:,.0f}")
    print(f"Worst 10-Yr Ending Wealth    : ${final_values[worst_idx]:,.0f} (Started {start_dates[worst_idx]}, CAGR: {cagr[worst_idx]*100:.2f}%)")

    # --- Plot all cumulative wealth paths ---
    years_axis = np.arange(MONTHS + 1) / 12.0
    fig, ax = plt.subplots(figsize=(11, 6.5))

    # Faint lines for every historical rolling 10-year window
    for path in windows:
        ax.plot(years_axis, path, color="#7f8c8d", alpha=0.14, linewidth=1.0)

    # Percentile cone & median
    p10_curve = np.percentile(windows, 10, axis=0)
    p50_curve = np.percentile(windows, 50, axis=0)
    p90_curve = np.percentile(windows, 90, axis=0)

    ax.fill_between(years_axis, p10_curve, p90_curve, color="#d4af37" if "GLD" in ticker_symbol else "#3498db", alpha=0.18, label="10th–90th Percentile Band")
    ax.plot(years_axis, p50_curve, color="#1f4e78", linewidth=2.5, label=f"Median Path (${median_val:,.0f})")
    ax.plot(years_axis, windows[best_idx], color="#2ca02c", linewidth=2.2, label=f"Best ({start_dates[best_idx]}: ${final_values[best_idx]:,.0f})")
    ax.plot(years_axis, windows[worst_idx], color="#d62728", linewidth=2.2, label=f"Worst ({start_dates[worst_idx]}: ${final_values[worst_idx]:,.0f})")
    ax.axhline(INITIAL_CAPITAL, color="black", linestyle="--", linewidth=1, label="Initial Capital")

    ax.set_title(
        f"{label} — All Rolling {HORIZON_YEARS}-Year Cumulative Wealth Paths ({len(windows)} Windows)",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("Years Invested")
    ax.set_ylabel("Portfolio Value ($)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    name, symbol = choose_instrument()
    monthly_prices = fetch_monthly_prices(symbol)
    paths, starts, finals = build_rolling_windows(monthly_prices)
    summarize_and_plot(name, symbol, paths, starts, finals)

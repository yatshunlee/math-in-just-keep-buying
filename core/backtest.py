"""Rolling-window historical backtest from abc.py."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

INSTRUMENTS = {
    "S&P 500 (SPY)": "SPY",
    "Nasdaq 100 (QQQ)": "QQQ",
    "MSCI World (URTH)": "URTH",
    "Hang Seng Index ETF (2800.HK)": "2800.HK",
    "US Total Bond Market (BND)": "BND",
    "Short-Term US Treasury (VGSH)": "VGSH",
    "Gold (GLD)": "GLD",
}


@dataclass(frozen=True)
class PortfolioResult:
    wealth: pd.Series
    weights: dict[str, float]
    rebalance: str
    start: str
    end: str


def build_portfolio_wealth(
    prices: Mapping[str, pd.Series],
    raw_weights: Mapping[str, float],
    rebalance: str = "monthly",
) -> PortfolioResult:
    """Combine aligned monthly price series into one wealth index starting at 1.

    ``monthly`` keeps weights constant by rebalancing every month. ``buy_hold``
    lets the weights drift after the initial allocation. Weights are normalized
    to sum to 1, so raw weights of 1 and 1 mean 50/50.
    """
    if rebalance not in {"monthly", "buy_hold"}:
        raise ValueError(f"Unknown rebalance mode: {rebalance}")

    weights = {ticker: float(weight) for ticker, weight in raw_weights.items() if weight > 0}
    if not weights:
        raise ValueError("At least one instrument needs a positive weight.")
    total = sum(weights.values())
    weights = {ticker: weight / total for ticker, weight in weights.items()}

    frame = pd.concat([prices[ticker] for ticker in weights], axis=1, join="inner").dropna()
    if frame.empty:
        raise ValueError("The selected instruments have no overlapping monthly history.")
    frame.columns = list(weights)

    weight_series = pd.Series(weights)
    if rebalance == "monthly":
        returns = frame.pct_change().dropna()
        if returns.empty:
            raise ValueError("Need at least two overlapping months to rebalance a portfolio.")
        compounded = (1.0 + returns.mul(weight_series, axis=1).sum(axis=1)).cumprod()
        start = pd.Series(1.0, index=[frame.index[0]])
        wealth = pd.concat([start, compounded])
    else:
        wealth = frame.div(frame.iloc[0]).mul(weight_series, axis=1).sum(axis=1)

    wealth.name = "portfolio_wealth"
    return PortfolioResult(
        wealth=wealth,
        weights=weights,
        rebalance=rebalance,
        start=frame.index[0].strftime("%Y-%m"),
        end=frame.index[-1].strftime("%Y-%m"),
    )


@dataclass(frozen=True)
class BacktestResult:
    windows: np.ndarray
    start_dates: list[str]
    end_dates: list[str]
    final_values: np.ndarray
    investment_cagrs: np.ndarray
    years: int
    months: int
    initial_capital: float
    monthly_contribution: float
    contribution_timing: str

    @property
    def cagrs(self) -> np.ndarray:
        """Investment CAGR only -- contributions are excluded."""
        return self.investment_cagrs

    @property
    def total_contributed(self) -> float:
        return float(self.monthly_contribution * self.months)

    @property
    def profits(self) -> np.ndarray:
        return self.final_values - self.initial_capital - self.total_contributed

    @property
    def count(self) -> int:
        return int(len(self.windows))

    def percentile_paths(self) -> dict[str, np.ndarray]:
        return {
            "p10": np.percentile(self.windows, 10, axis=0),
            "p50": np.percentile(self.windows, 50, axis=0),
            "p90": np.percentile(self.windows, 90, axis=0),
        }


def download_monthly_prices(ticker: str) -> pd.Series:
    """Monthly adjusted closes (a total-return proxy) for a Yahoo ticker."""
    frame = yf.download(
        ticker,
        period="max",
        interval="1mo",
        auto_adjust=True,
        progress=False,
    )
    if frame.empty or "Close" not in frame.columns:
        raise ValueError(f"No monthly price data returned for '{ticker}'.")

    close = frame["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()
    if close.empty:
        raise ValueError(f"'{ticker}' has no usable monthly closes.")
    if isinstance(close.index, pd.DatetimeIndex) and close.index.tz is not None:
        close = close.copy()
        close.index = close.index.tz_localize(None)
    close.name = ticker
    return close


def classify_regime(prices: pd.Series, window: int = 10) -> pd.DataFrame:
    """Classify each month as bullish or bearish using a moving-average rule.

    Bullish: monthly close >= `window`-month simple moving average.
    Bearish: monthly close < `window`-month simple moving average.

    Also reports drawdown from the running peak for context.
    """
    if window < 2:
        raise ValueError("window must be at least 2 months")
    close = prices.dropna().astype(float)
    sma = close.rolling(window).mean()
    peak = close.cummax()
    drawdown = close / peak - 1.0
    regime = np.where(close >= sma, "Bullish", "Bearish")
    # Before the SMA exists there is not enough history to classify.
    regime = pd.Series(regime, index=close.index, dtype="object")
    regime[sma.isna()] = "Unknown"
    return pd.DataFrame(
        {
            "price": close,
            "sma": sma,
            "drawdown": drawdown,
            "regime": regime,
        }
    )


def rolling_backtest(
    prices: pd.Series,
    years: int = 10,
    initial_capital: float = 100_000,
    monthly_contribution: float = 0.0,
    contribution_timing: str = "end",
) -> BacktestResult:
    """Run every overlapping window with an initial sum and monthly additions.

    `prices` can be a single asset's adjusted price or a portfolio wealth index.
    Contributions are assumed to be the same nominal amount each month.
    """
    months = years * 12
    if len(prices) <= months:
        raise ValueError(
            f"Only {len(prices)} months of history; need more than {months} "
            f"for a {years}-year rolling backtest."
        )
    if contribution_timing not in {"end", "beginning"}:
        raise ValueError(f"Unknown contribution timing: {contribution_timing}")

    contribution = float(monthly_contribution)
    windows: list[np.ndarray] = []
    starts: list[str] = []
    ends: list[str] = []
    finals: list[float] = []
    investment_cagrs: list[float] = []

    for start in range(len(prices) - months):
        segment = prices.iloc[start : start + months + 1]
        values = segment.to_numpy(dtype=float)

        path = np.empty(months + 1, dtype=float)
        balance = float(initial_capital)
        path[0] = balance
        for month in range(1, months + 1):
            growth = values[month] / values[month - 1]
            if contribution_timing == "beginning":
                balance = (balance + contribution) * growth
            else:
                balance = balance * growth + contribution
            path[month] = balance

        windows.append(path)
        starts.append(segment.index[0].strftime("%Y-%m"))
        ends.append(segment.index[-1].strftime("%Y-%m"))
        finals.append(float(path[-1]))
        investment_cagrs.append(float((values[-1] / values[0]) ** (1.0 / years) - 1.0))

    return BacktestResult(
        windows=np.asarray(windows),
        start_dates=starts,
        end_dates=ends,
        final_values=np.asarray(finals),
        investment_cagrs=np.asarray(investment_cagrs),
        years=years,
        months=months,
        initial_capital=float(initial_capital),
        monthly_contribution=contribution,
        contribution_timing=contribution_timing,
    )

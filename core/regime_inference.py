"""Regime-inference machinery for overlapping DCA / lump-sum cohorts.

The statistical issue is that rolling k-month cohorts overlap: cohorts starting
l months apart share k - l monthly returns, so their ending values are serially
correlated. Naive two-sample tests (Mann-Whitney, Welch t) treat them as
independent and understate uncertainty.

This module implements:
  1. Newey-West HAC OLS on overlapping cohorts with Bartlett bandwidth >= k - 1.
  2. Stationary block bootstrap of the base monthly (asset returns, regime)
     tuples, reconstructing portfolio wealth, SMA regime labels and DCA /
     lump-sum cohort paths inside each replicate.
  3. Regime-blind placebo nulls (circular regime-label shift preserving sticky
     regimes, i.i.d. shuffle, and unconditional cohort draws of the same sizes).
  4. Entry-regime vs path-regime separation with lump-sum vs DCA side by side.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

BULLISH = "Bullish"
BEARISH = "Bearish"
UNKNOWN = "Unknown"


@dataclass(frozen=True)
class MonthlyTuples:
    """Base monthly tuples: asset returns from month t to t+1 plus S_t."""

    returns: pd.DataFrame  # index = start date t, columns = tickers
    ref_ticker: str
    regime: np.ndarray  # S_t aligned with returns.index
    weights: dict[str, float]
    rebalance: str
    regime_window: int


@dataclass(frozen=True)
class CohortOutcomes:
    dca: np.ndarray
    lump_sum: np.ndarray
    entry: np.ndarray
    path_bullish_share: np.ndarray
    late_bearish_share: np.ndarray


@dataclass(frozen=True)
class HacFit:
    coef: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    n: int
    lag: int


def _sma_regime(prices: np.ndarray, window: int) -> np.ndarray:
    """Apply the same price >= trailing SMA rule as core.backtest.classify_regime."""
    series = pd.Series(prices, dtype=float)
    sma = series.rolling(window).mean()
    labels = np.where(
        sma.isna(),
        UNKNOWN,
        np.where(series.to_numpy() >= sma.to_numpy(), BULLISH, BEARISH),
    )
    return np.asarray(labels, dtype=object)


def build_monthly_tuples(
    prices_by_ticker: Mapping[str, pd.Series],
    weights: Mapping[str, float],
    rebalance: str,
    ref_ticker: str,
    regime_window: int,
) -> MonthlyTuples:
    """Align monthly returns and the reference instrument's start-of-month regime.

    Tuple t contains (r_{i,t+1} for each selected asset, S_t), where
    r_{i,t+1} = p_{i,t+1} / p_{i,t} - 1 and S_t is the regime at price date t.
    This matches `rolling_backtest`, where a cohort starting at price date t
    uses the k monthly returns r_{t+1}, ..., r_{t+k}.
    """
    if rebalance not in {"monthly", "buy_hold"}:
        raise ValueError(f"Unknown rebalance mode: {rebalance}")
    if ref_ticker not in prices_by_ticker:
        raise ValueError(f"Reference ticker '{ref_ticker}' is not in the selected assets.")
    if regime_window < 2:
        raise ValueError("regime_window must be at least 2 months")

    clean_weights = {ticker: float(w) for ticker, w in weights.items() if w > 0}
    total = sum(clean_weights.values())
    if total <= 0:
        raise ValueError("Portfolio weights must sum to a positive number.")
    clean_weights = {ticker: w / total for ticker, w in clean_weights.items()}

    frame = pd.concat(
        [prices_by_ticker[ticker].rename(ticker) for ticker in clean_weights],
        axis=1,
        join="inner",
    ).dropna()
    if len(frame) <= regime_window + 2:
        raise ValueError("Not enough common monthly history to build regime tuples.")

    # Return realized from date t to date t+1, indexed by the start date t.
    next_returns = frame.pct_change().shift(-1).dropna()
    ref_prices = frame[ref_ticker]
    regime = (
        _sma_regime(ref_prices.to_numpy(dtype=float), regime_window)[:-1]
    )
    regime = np.asarray(regime, dtype=object)
    if len(regime) != len(next_returns):
        raise ValueError("Regime and return tuples are misaligned.")

    return MonthlyTuples(
        returns=next_returns,
        ref_ticker=ref_ticker,
        regime=regime,
        weights=clean_weights,
        rebalance=rebalance,
        regime_window=regime_window,
    )


def simulate_cohorts(
    tuples: MonthlyTuples,
    months: int,
    initial_capital: float,
    monthly_contribution: float,
    contribution_timing: str,
    regime_override: np.ndarray | None = None,
) -> CohortOutcomes:
    """Vectorized DCA and lump-sum ending values for every k-month cohort start.

    Uses cumulative products so all starts are computed in O(T), which makes
    large block-bootstrap studies practical.
    """
    if contribution_timing not in {"end", "beginning"}:
        raise ValueError(f"Unknown contribution timing: {contribution_timing}")
    regimes = tuples.regime if regime_override is None else regime_override
    R = tuples.returns.to_numpy(dtype=float)
    tickers = list(tuples.returns.columns)
    w = np.array([tuples.weights[ticker] for ticker in tickers], dtype=float)

    if tuples.rebalance == "monthly":
        gross = 1.0 + R @ w
    else:
        # Buy and hold: portfolio wealth = sum_i w_i * P_{i,t} / P_{i,0}.
        price_paths = np.vstack([np.ones(len(tickers)), np.cumprod(1.0 + R, axis=0)])
        wealth = price_paths @ w
        gross = wealth[1:] / wealth[:-1]

    cum = np.concatenate([[1.0], np.cumprod(gross)])  # cum[j] = prod_{i<j} gross[i]
    inv = 1.0 / cum
    prefix_inv = np.concatenate([[0.0], np.cumsum(inv)])
    n_starts = len(gross) - months + 1
    if n_starts < 2:
        raise ValueError(f"Need more than {months} monthly tuples for a {months}-month cohort.")

    starts = np.arange(n_starts)
    growth = cum[starts + months] / cum[starts]  # k-month gross return
    lump_sum = float(initial_capital) * growth

    contribution = float(monthly_contribution)
    if contribution_timing == "end":
        # I * prod g + C * sum_{m=1..k} prod_{j=s+m..s+k-1} g_j
        dca = (
            float(initial_capital) * growth
            + contribution * cum[starts + months]
            * (prefix_inv[starts + months + 1] - prefix_inv[starts + 1])
        )
    else:
        # (I + C) * prod g + C * sum_{m=1..k-1} prod_{j=s+m..s+k-1} g_j
        dca = (
            (float(initial_capital) + contribution) * growth
            + contribution * cum[starts + months]
            * (prefix_inv[starts + months] - prefix_inv[starts + 1])
        )

    bull_prefix = np.concatenate([[0.0], np.cumsum((regimes == BULLISH).astype(float))])
    bear_prefix = np.concatenate([[0.0], np.cumsum((regimes == BEARISH).astype(float))])
    known_prefix = np.concatenate([[0.0], np.cumsum((regimes != UNKNOWN).astype(float))])

    known_months = np.maximum(known_prefix[starts + months] - known_prefix[starts], 1.0)
    path_bullish_share = (bull_prefix[starts + months] - bull_prefix[starts]) / known_months
    half = months // 2
    late_known = np.maximum(known_prefix[starts + months] - known_prefix[starts + half], 1.0)
    late_bearish_share = (bear_prefix[starts + months] - bear_prefix[starts + half]) / late_known

    return CohortOutcomes(
        dca=dca,
        lump_sum=lump_sum,
        entry=np.asarray(regimes[starts], dtype=object),
        path_bullish_share=path_bullish_share,
        late_bearish_share=late_bearish_share,
    )


def hac_ols(y: np.ndarray, X: np.ndarray, max_lag: int) -> HacFit:
    """OLS with Newey-West HAC standard errors (Bartlett kernel).

    For k-month overlapping cohorts started every month, cohorts l months apart
    share k - l returns, so a lag bandwidth of at least k - 1 captures every
    overlapping pair.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[mask], X[mask]
    n, k = X.shape
    if n <= k + 1:
        raise ValueError("Not enough valid observations for HAC regression.")

    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = X * (y - X @ beta)[:, None]
    lag = int(min(max(0, max_lag), n - 2))
    meat = u.T @ u
    for distance in range(1, lag + 1):
        weight = 1.0 - distance / (lag + 1.0)
        cross = u[distance:].T @ u[:-distance]
        meat += weight * (cross + cross.T)

    bread = np.linalg.pinv(X.T @ X)
    variance = bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(variance), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = beta / se
    p_values = 2.0 * stats.t.sf(np.abs(t_values), df=max(n - k, 1))
    p_values = np.where(np.isfinite(p_values), p_values, 1.0)
    return HacFit(coef=beta, se=se, t=t_values, p=p_values, n=n, lag=lag)


def stationary_block_indices(length: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular stationary-bootstrap index path with geometric block lengths."""
    mean_block = max(2, int(mean_block))
    draw_new_prob = 1.0 / mean_block
    indices = np.empty(length, dtype=int)
    position = int(rng.integers(0, length))
    for i in range(length):
        indices[i] = position
        if rng.random() < draw_new_prob:
            position = int(rng.integers(0, length))
        else:
            position = (position + 1) % length
    return indices


@dataclass(frozen=True)
class RegimeInference:
    months: int
    n_bullish: int
    n_bearish: int
    summary: pd.DataFrame
    lag_sensitivity: pd.DataFrame
    entry_vs_path: pd.DataFrame
    bootstrap_delta: dict[str, np.ndarray]
    placebo_delta: dict[str, dict[str, np.ndarray]]
    late_bearish_share: dict[str, float]


def _two_sided_pvalue(null: np.ndarray, observed: float) -> float:
    null = null[np.isfinite(null)]
    if len(null) == 0 or not np.isfinite(observed):
        return float("nan")
    return float((1 + np.sum(np.abs(null) >= abs(observed))) / (len(null) + 1))


def run_regime_inference(
    tuples: MonthlyTuples,
    months: int,
    initial_capital: float,
    monthly_contribution: float,
    contribution_timing: str,
    bootstrap_reps: int = 400,
    mean_block_length: int = 12,
    seed: int = 2027,
) -> RegimeInference:
    """Estimate and test the entry-regime spread for DCA and lump-sum cohorts."""
    obs = simulate_cohorts(
        tuples, months, initial_capital, monthly_contribution, contribution_timing
    )
    valid = (obs.entry == BULLISH) | (obs.entry == BEARISH)
    bullish = obs.entry == BULLISH
    n_bull = int(bullish.sum())
    n_bear = int((obs.entry == BEARISH).sum())
    if n_bull < 2 or n_bear < 2:
        raise ValueError("Need at least 2 bullish-start and 2 bearish-start cohorts.")

    strategies = {"DCA": obs.dca, "Lump-sum": obs.lump_sum}
    design = np.column_stack([np.ones(valid.sum()), bullish[valid].astype(float)])
    rng = np.random.default_rng(seed)
    T = len(tuples.regime)
    boot_store: dict[str, np.ndarray] = {}
    placebo_store: dict[str, dict[str, np.ndarray]] = {}

    # 1. Observed entry-regime HAC regressions and lag sensitivity.
    fits = {
        name: hac_ols(values[valid], design, max_lag=months - 1)
        for name, values in strategies.items()
    }
    spread = {name: float(fit.coef[1]) for name, fit in fits.items()}
    summary_rows: list[dict[str, float | str]] = []
    lag_rows: list[dict[str, float | str]] = []

    for name, values in strategies.items():
        boot_deltas = np.full(bootstrap_reps, np.nan)
        placebos = {
            "Circular regime shift (sticky)": np.full(bootstrap_reps, np.nan),
            "Shuffle regime labels (i.i.d.)": np.full(bootstrap_reps, np.nan),
            "Unconditional cohort draws": np.full(bootstrap_reps, np.nan),
        }
        pooled = values[valid]

        for rep in range(bootstrap_reps):
            # Stationary block bootstrap of base monthly tuples; regime is
            # recomputed inside the replicate from its own reference price path.
            idx = stationary_block_indices(T, mean_block_length, rng)
            rep_returns = tuples.returns.iloc[idx].reset_index(drop=True)
            rep_ref = rep_returns[tuples.ref_ticker].to_numpy(dtype=float)
            rep_prices = np.concatenate([[1.0], np.cumprod(1.0 + rep_ref)])
            rep_regime = _sma_regime(rep_prices, tuples.regime_window)[:T]
            rep_tuples = MonthlyTuples(
                returns=rep_returns,
                ref_ticker=tuples.ref_ticker,
                regime=rep_regime,
                weights=tuples.weights,
                rebalance=tuples.rebalance,
                regime_window=tuples.regime_window,
            )
            rep_out = simulate_cohorts(
                rep_tuples, months, initial_capital, monthly_contribution, contribution_timing
            )
            rep_valid = (rep_out.entry == BULLISH) | (rep_out.entry == BEARISH)
            if np.any(rep_valid & (rep_out.entry == BULLISH)) and np.any(
                rep_valid & (rep_out.entry == BEARISH)
            ):
                y_rep = rep_out.dca if name == "DCA" else rep_out.lump_sum
                boot_deltas[rep] = float(
                    np.mean(y_rep[rep_valid & (rep_out.entry == BULLISH)])
                    - np.mean(y_rep[rep_valid & (rep_out.entry == BEARISH)])
                )

            # Placebo 1: circularly shift regime labels (preserves sticky durations).
            shift = int(rng.integers(1, T))
            shifted = np.roll(tuples.regime, shift)
            shifted[: tuples.regime_window - 1] = UNKNOWN
            # Reuse observed outcomes; only entry labels move.
            shifted_entry = shifted[: len(obs.entry)]
            shifted_valid = (shifted_entry == BULLISH) | (shifted_entry == BEARISH)
            if np.any(shifted_valid & (shifted_entry == BULLISH)) and np.any(
                shifted_valid & (shifted_entry == BEARISH)
            ):
                placebos["Circular regime shift (sticky)"][rep] = float(
                    np.mean(values[shifted_valid & (shifted_entry == BULLISH)])
                    - np.mean(values[shifted_valid & (shifted_entry == BEARISH)])
                )

            # Placebo 2: i.i.d. permutation of regime labels (destroys persistence).
            permuted = rng.permutation(tuples.regime)
            permuted[: tuples.regime_window - 1] = UNKNOWN
            perm_entry = permuted[: len(obs.entry)]
            perm_valid = (perm_entry == BULLISH) | (perm_entry == BEARISH)
            if np.any(perm_valid & (perm_entry == BULLISH)) and np.any(
                perm_valid & (perm_entry == BEARISH)
            ):
                placebos["Shuffle regime labels (i.i.d.)"][rep] = float(
                    np.mean(values[perm_valid & (perm_entry == BULLISH)])
                    - np.mean(values[perm_valid & (perm_entry == BEARISH)])
                )

            # Placebo 3: regime-blind cohort draws of the same sizes n_A, n_B.
            draws_bull = rng.choice(pooled, size=n_bull, replace=True)
            draws_bear = rng.choice(pooled, size=n_bear, replace=True)
            placebos["Unconditional cohort draws"][rep] = float(
                np.mean(draws_bull) - np.mean(draws_bear)
            )

        boot_store[name] = boot_deltas
        placebo_store[name] = placebos
        if np.any(np.isfinite(boot_deltas)):
            ci_low, ci_high = np.nanpercentile(boot_deltas, [2.5, 97.5])
            boot_se = float(np.nanstd(boot_deltas, ddof=1))
        else:
            ci_low = ci_high = boot_se = float("nan")
        row: dict[str, float | str] = {
            "Bullish starts": n_bull,
            "Bearish starts": n_bear,
            "Bullish mean ending value": float(np.mean(values[valid & bullish])),
            "Bearish mean ending value": float(np.mean(values[valid & ~bullish])),
            "Entry spread (bullish - bearish)": spread[name],
            "HAC SE (lag k-1)": float(fits[name].se[1]),
            "HAC t (lag k-1)": float(fits[name].t[1]),
            "HAC p (lag k-1)": float(fits[name].p[1]),
            "Block-bootstrap SE": boot_se,
            "Bootstrap 95% CI low": float(ci_low),
            "Bootstrap 95% CI high": float(ci_high),
        }
        for null_name, null_values in placebos.items():
            row[f"Placebo p: {null_name}"] = _two_sided_pvalue(null_values, spread[name])
        summary_rows.append({"strategy": name, **row})

        for multiplier in (1, 2, 4):
            target_lag = multiplier * (months - 1)
            lag_fit = hac_ols(values[valid], design, max_lag=target_lag)
            lag_rows.append(
                {
                    "strategy": name,
                    "HAC lag used (months)": lag_fit.lag,
                    "Bandwidth target": (
                        f"{multiplier}x(k-1) = {target_lag} mo"
                        + (" (capped at n-2)" if lag_fit.lag < target_lag else "")
                    ),
                    "Entry spread": float(lag_fit.coef[1]),
                    "HAC SE": float(lag_fit.se[1]),
                    "HAC t": float(lag_fit.t[1]),
                    "HAC p": float(lag_fit.p[1]),
                }
            )

    # 2. Entry regime vs path regime (HAC lag k-1), DCA and lump-sum side by side.
    path_rows: list[dict[str, float | str]] = []
    for name, values in strategies.items():
        y = values[valid]
        entry_d = bullish[valid].astype(float)
        path_share = obs.path_bullish_share[valid]
        for model_name, columns, terms in [
            ("Entry only", [entry_d], ["Entry bullish"]),
            ("Path only", [path_share], ["Path bullish share (+100pp)"]),
            ("Entry + path", [entry_d, path_share], ["Entry bullish", "Path bullish share (+100pp)"]),
        ]:
            X = np.column_stack([np.ones(len(y)), *columns])
            fit = hac_ols(y, X, max_lag=months - 1)
            for index, term in enumerate(terms, start=1):
                path_rows.append(
                    {
                        "strategy": name,
                        "model": model_name,
                        "term": term,
                        "coefficient": float(fit.coef[index]),
                        "HAC SE": float(fit.se[index]),
                        "HAC t": float(fit.t[index]),
                        "HAC p": float(fit.p[index]),
                    }
                )

    late_bearish = {
        "Bullish start": float(np.mean(obs.late_bearish_share[valid & bullish])),
        "Bearish start": float(np.mean(obs.late_bearish_share[valid & ~bullish])),
    }
    return RegimeInference(
        months=months,
        n_bullish=n_bull,
        n_bearish=n_bear,
        summary=pd.DataFrame(summary_rows),
        lag_sensitivity=pd.DataFrame(lag_rows),
        entry_vs_path=pd.DataFrame(path_rows),
        bootstrap_delta=boot_store,
        placebo_delta=placebo_store,
        late_bearish_share=late_bearish,
    )

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy import stats

from core.backtest import (
    INSTRUMENTS,
    build_portfolio_wealth,
    classify_regime,
    download_monthly_prices,
    rolling_backtest,
)
from core.regime_inference import build_monthly_tuples, run_regime_inference
from ui import compact_money, currency_selector, explainer, metrics, money, page_header, pct, show_table

page_header(
    "Weighted portfolio rolling backtest",
    "From `abc.py`: every overlapping holding period of a configurable, weighted portfolio.",
)

currency_selector()


@st.cache_data(ttl=86_400, show_spinner="Downloading monthly prices…")
def cached_prices(ticker: str) -> pd.Series:
    return download_monthly_prices(ticker)


st.sidebar.header("Portfolio inputs")
selected = st.sidebar.multiselect(
    "Instruments",
    options=[*INSTRUMENTS, "Custom ticker"],
    default=["S&P 500 (SPY)", "Gold (GLD)"],
)
custom_symbol = ""
if "Custom ticker" in selected:
    custom_symbol = st.sidebar.text_input("Custom Yahoo ticker", value="GLD").strip().upper()

assets: list[tuple[str, str]] = []
for label in selected:
    ticker = custom_symbol if label == "Custom ticker" else INSTRUMENTS[label]
    if not ticker or any(existing == ticker for _, existing in assets):
        continue
    assets.append((f"Custom ({ticker})" if label == "Custom ticker" else label, ticker))

if not assets:
    st.info("Pick at least one instrument in the sidebar to run the backtest.")
    st.stop()

st.sidebar.markdown("**Weights** — all default to 1, i.e. equally weighted; normalized to 100%.")
raw_weights: dict[str, float] = {}
for label, ticker in assets:
    raw_weights[ticker] = st.sidebar.number_input(
        f"{label} ({ticker})", 0.0, 100.0, 1.0, 0.05, format="%.2f"
    )

years = st.sidebar.slider("Holding period (years)", 3, 30, 10)
initial_capital = st.sidebar.number_input(
    "Initial capital", 1.0, 1e11, 100_000.0, step=10_000.0, format="%.0f"
)
monthly_contribution = st.sidebar.number_input(
    "Monthly contribution", 0.0, 1e9, 0.0, step=1_000.0, format="%.0f"
)
contribution_timing = st.sidebar.selectbox(
    "Contribution timing",
    ["End of month", "Start of month"],
    help="End of month is the usual payroll/DCA assumption: the deposit does not earn that month's return.",
)
data_start = st.sidebar.selectbox(
    "Earliest window start",
    ["All history", "2000-01-01", "2010-01-01", "2020-01-01"],
)
rebalance_label = st.sidebar.radio(
    "Rebalancing",
    ["Monthly (constant weights)", "Buy and hold (weights drift)"],
)
rebalance = "monthly" if rebalance_label.startswith("Monthly") else "buy_hold"

try:
    prices_by_ticker: dict[str, pd.Series] = {}
    for _, ticker in assets:
        series = cached_prices(ticker)
        if data_start != "All history":
            series = series[series.index >= pd.Timestamp(data_start)]
        prices_by_ticker[ticker] = series

    portfolio = build_portfolio_wealth(prices_by_ticker, raw_weights, rebalance)
    result = rolling_backtest(
        portfolio.wealth,
        years=years,
        initial_capital=initial_capital,
        monthly_contribution=monthly_contribution,
        contribution_timing="end" if contribution_timing.startswith("End") else "beginning",
    )
except Exception as exc:  # network errors, missing tickers, short/common history
    st.error(f"Backtest could not run: {exc}")
    st.stop()

final = result.final_values
best = int(np.argmax(final))
worst = int(np.argmin(final))
label_by_ticker = {ticker: label for label, ticker in assets}
weights_text = " / ".join(
    f"{label_by_ticker[ticker]} {pct(weight)}" for ticker, weight in portfolio.weights.items()
)

st.subheader(f"{years}-year rolling windows")
metrics(
    [
        ("Windows tested", str(result.count)),
        ("Median ending value", compact_money(float(np.median(final))), money(float(np.median(final)))),
        ("Total contributed", compact_money(result.total_contributed), money(result.total_contributed)),
        ("Median profit", compact_money(float(np.median(result.profits))), money(float(np.median(result.profits)))),
        ("10th percentile", compact_money(float(np.percentile(final, 10))), money(float(np.percentile(final, 10)))),
        ("90th percentile", compact_money(float(np.percentile(final, 90))), money(float(np.percentile(final, 90)))),
        ("Worst investment CAGR", pct(float(result.cagrs[worst]))),
        ("Best investment CAGR", pct(float(result.cagrs[best]))),
    ]
)
st.caption(
    f"Portfolio: {weights_text}. {rebalance_label}. "
    f"Initial {money(result.initial_capital)} plus {money(monthly_contribution)} "
    f"at the {contribution_timing.lower()}. "
    f"Common history: {portfolio.start} to {portfolio.end}. "
    f"Best start {result.start_dates[best]} ({money(final[best])}), "
    f"worst start {result.start_dates[worst]} ({money(final[worst])}; ranked by ending value). "
    "CAGR figures exclude contributions. Hover KPI cards for exact amounts."
)

axis = np.arange(result.months + 1) / 12.0
no_investment = result.initial_capital + result.monthly_contribution * np.arange(result.months + 1)
currency = st.session_state.get("currency", "HK$")

st.markdown("**Selected portfolio vs 100% SPY (same settings)**")
spy_result = None
spy_series = None
common_starts: list[str] = []
selected_common = np.array([], dtype=float)
spy_common = np.array([], dtype=float)
try:
    spy_series = cached_prices("SPY")
    if data_start != "All history":
        spy_series = spy_series[spy_series.index >= pd.Timestamp(data_start)]
    spy_result = rolling_backtest(
        spy_series,
        years=years,
        initial_capital=initial_capital,
        monthly_contribution=monthly_contribution,
        contribution_timing="end" if contribution_timing.startswith("End") else "beginning",
    )
    selected_by_start = {start: value for start, value in zip(result.start_dates, result.final_values)}
    spy_by_start = {start: value for start, value in zip(spy_result.start_dates, spy_result.final_values)}
    common_starts = [start for start in result.start_dates if start in spy_by_start]
    if not common_starts:
        st.info("No overlapping start dates with SPY for this horizon/date range.")
    else:
        selected_common = np.array([selected_by_start[start] for start in common_starts], dtype=float)
        spy_common = np.array([spy_by_start[start] for start in common_starts], dtype=float)
        diffs = selected_common - spy_common
        median_diff = float(np.median(diffs))
        mean_diff = float(np.mean(diffs))
        win_rate = float(np.mean(diffs > 0))
        tie_rate = float(np.mean(diffs == 0))

        # Rank-based paired test (robust to non-normal differences).
        nonzero = diffs[diffs != 0]
        if len(nonzero) >= 1:
            w_stat, p_value = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
            p_text = f"{p_value:.4g}"
            w_text = f"{w_stat:.1f}"
        else:
            p_text = "n/a"
            w_text = "n/a"

        compare_df = pd.DataFrame(
            [
                {"metric": "Common windows", "value": f"{len(common_starts)}"},
                {"metric": "Selected median ending value", "value": money(float(np.median(selected_common)))},
                {"metric": "100% SPY median ending value", "value": money(float(np.median(spy_common)))},
                {"metric": "Median difference (selected - SPY)", "value": money(median_diff)},
                {"metric": "Mean difference (selected - SPY)", "value": money(mean_diff)},
                {"metric": "Selected beats SPY", "value": pct(win_rate)},
                {"metric": "Ties", "value": pct(tie_rate)},
                {"metric": "Wilcoxon signed-rank W", "value": w_text},
                {"metric": "p-value (two-sided)", "value": p_text},
            ]
        )
        st.dataframe(compare_df, hide_index=True, width="stretch")

        view_options = ["Both", "Selected portfolio only", "100% SPY only"]
        view_mode = st.selectbox("Visualize", view_options, index=0, key="spy_compare_view")

        def _window_drawdowns(paths: np.ndarray) -> np.ndarray:
            peaks = np.maximum.accumulate(paths, axis=1)
            return paths / peaks - 1.0

        def _add_band(fig_obj: go.Figure, x: np.ndarray, paths: np.ndarray, name: str, color: str, dash: str = "solid") -> None:
            p10 = np.percentile(paths, 10, axis=0)
            p50 = np.percentile(paths, 50, axis=0)
            p90 = np.percentile(paths, 90, axis=0)
            fig_obj.add_trace(go.Scatter(x=x, y=p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig_obj.add_trace(
                go.Scatter(
                    x=x,
                    y=p10,
                    mode="lines",
                    fill="tonexty",
                    fillcolor=color.replace("rgb", "rgba").replace(")", ", 0.12)") if color.startswith("rgb") else color,
                    line=dict(width=0),
                    name=f"{name} 10th–90th band",
                    hoverinfo="skip",
                )
            )
            fig_obj.add_trace(
                go.Scatter(
                    x=x,
                    y=p50,
                    mode="lines",
                    name=f"{name} median",
                    line=dict(color=color, width=2.8, dash=dash),
                    hovertemplate=name + " median<br>Year %{x:.2f}<br>Value " + currency + "%{y:,.0f}<extra></extra>",
                )
            )

        path_fig = go.Figure()
        if view_mode in {"Both", "Selected portfolio only"}:
            _add_band(path_fig, axis, result.windows, "Selected portfolio", "rgb(31, 78, 120)")
        if view_mode in {"Both", "100% SPY only"}:
            _add_band(path_fig, axis, spy_result.windows, "100% SPY", "rgb(255, 127, 14)", dash="dot")
        path_fig.add_trace(
            go.Scatter(
                x=axis,
                y=no_investment,
                mode="lines",
                name="No investment (cash only)",
                line=dict(color="#7f3c8d", width=2, dash="dash"),
                hovertemplate="No investment<br>Year %{x:.2f}<br>Value " + currency + "%{y:,.0f}<extra></extra>",
            )
        )
        path_fig.update_layout(
            title="Rolling-window wealth paths: median + 10th–90th band",
            xaxis_title="Years invested",
            yaxis_title=f"Portfolio value ({currency})",
            yaxis_tickprefix=currency,
            yaxis_separatethousands=True,
            height=420,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(path_fig, width="stretch")

        dd_fig = go.Figure()
        if view_mode in {"Both", "Selected portfolio only"}:
            sel_dd = _window_drawdowns(result.windows) * 100
            dd_fig.add_trace(go.Scatter(x=axis, y=np.percentile(sel_dd, 50, axis=0), mode="lines", name="Selected median drawdown", line=dict(color="rgb(31, 78, 120)", width=2.5), hovertemplate="Selected median<br>Year %{x:.2f}<br>Drawdown %{y:.2f}%<extra></extra>"))
            dd_fig.add_trace(go.Scatter(x=axis, y=np.percentile(sel_dd, 10, axis=0), mode="lines", name="Selected 10th pct drawdown (worse)", line=dict(color="rgb(31, 78, 120)", width=1, dash="dash"), hovertemplate="Selected 10th pct<br>Year %{x:.2f}<br>Drawdown %{y:.2f}%<extra></extra>"))
        if view_mode in {"Both", "100% SPY only"}:
            spy_dd = _window_drawdowns(spy_result.windows) * 100
            dd_fig.add_trace(go.Scatter(x=axis, y=np.percentile(spy_dd, 50, axis=0), mode="lines", name="100% SPY median drawdown", line=dict(color="rgb(255, 127, 14)", width=2.5, dash="dot"), hovertemplate="SPY median<br>Year %{x:.2f}<br>Drawdown %{y:.2f}%<extra></extra>"))
            dd_fig.add_trace(go.Scatter(x=axis, y=np.percentile(spy_dd, 10, axis=0), mode="lines", name="100% SPY 10th pct drawdown (worse)", line=dict(color="rgb(255, 127, 14)", width=1, dash="dot"), hovertemplate="SPY 10th pct<br>Year %{x:.2f}<br>Drawdown %{y:.2f}%<extra></extra>"))
        dd_fig.add_hline(y=0, line_color="black", line_width=1)
        dd_fig.update_layout(
            title="Drawdown within each rolling window (stability / pain)",
            xaxis_title="Years invested",
            yaxis_title="Drawdown (%)",
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(dd_fig, width="stretch")

        # Calendar-based volatility/stability on common history (monthly returns).
        common_prices = pd.concat(
            [portfolio.wealth.rename("selected"), spy_series.rename("spy")], axis=1, join="inner"
        ).dropna()
        common_rets = common_prices.pct_change().dropna()
        if not common_rets.empty:
            vol_fig = go.Figure()
            if view_mode in {"Both", "Selected portfolio only"}:
                sel_vol = common_rets["selected"].rolling(12).std() * np.sqrt(12) * 100
                vol_fig.add_trace(go.Scatter(x=sel_vol.index, y=sel_vol, mode="lines", name="Selected 12m rolling vol", line=dict(color="rgb(31, 78, 120)", width=2)))
            if view_mode in {"Both", "100% SPY only"}:
                spy_vol = common_rets["spy"].rolling(12).std() * np.sqrt(12) * 100
                vol_fig.add_trace(go.Scatter(x=spy_vol.index, y=spy_vol, mode="lines", name="100% SPY 12m rolling vol", line=dict(color="rgb(255, 127, 14)", width=2, dash="dot")))
            vol_fig.update_layout(title="Rolling 12-month annualized volatility", xaxis_title="Date", yaxis_title="Annualized vol (%)", height=320, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(vol_fig, width="stretch")

            def _max_dd(series: pd.Series) -> float:
                peak = series.cummax()
                return float((series / peak - 1.0).min())

            rows = []
            for name, col in [("Selected portfolio", "selected"), ("100% SPY", "spy")]:
                if (view_mode == "Selected portfolio only" and col == "spy") or (view_mode == "100% SPY only" and col == "selected"):
                    continue
                rets = common_rets[col]
                wealth = (1 + rets).cumprod()
                rows.append({
                    "series": name,
                    "ann_return": pct(float((1 + rets.mean()) ** 12 - 1)),
                    "ann_vol": pct(float(rets.std() * np.sqrt(12))),
                    "max_drawdown": pct(_max_dd(wealth)),
                    "worst_month": pct(float(rets.min())),
                    "best_month": pct(float(rets.max())),
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        diff_fig = go.Figure()
        diff_fig.add_trace(
            go.Bar(
                x=common_starts,
                y=diffs,
                name="Selected - 100% SPY",
                marker_color=np.where(diffs >= 0, "#2ca02c", "#d62728"),
                hovertemplate="Start %{x}<br>Difference " + currency + "%{y:,.0f}<extra></extra>",
            )
        )
        diff_fig.add_hline(y=0, line_color="black", line_width=1)
        diff_fig.update_layout(
            title="Ending-value difference by start date (Selected - 100% SPY)",
            xaxis_title="Window start",
            yaxis_title=f"Difference ({currency})",
            yaxis_tickprefix=currency,
            yaxis_separatethousands=True,
            height=320,
            margin=dict(l=20, r=20, t=45, b=20),
            showlegend=False,
        )
        st.plotly_chart(diff_fig, width="stretch")

        st.caption(
            "Comparison uses only start dates available in both series. "
            "Drawdown/volatility charts show stability: lower/worse drawdowns and higher rolling vol mean a bumpier ride. "
            "Wilcoxon signed-rank is a rank-based paired test on per-window differences (no normality assumption). "
            "Rolling windows overlap, so p-values are descriptive rather than strict significance."
        )
except Exception as exc:
    st.info(f"SPY comparison unavailable: {exc}")


st.markdown("**Every historical path (grey) with the important lines highlighted**")
percentiles = result.percentile_paths()

ref_labels = {ticker: label for label, ticker in assets}
ref_tickers = [ticker for _, ticker in assets]
default_ref = "SPY" if "SPY" in ref_tickers else ref_tickers[0]
ref_col1, ref_col2, ref_col3 = st.columns([2, 1, 1])
with ref_col1:
    ref_ticker = st.selectbox(
        "Color start points by regime of",
        ref_tickers,
        index=ref_tickers.index(default_ref),
        format_func=lambda ticker: f"{ref_labels[ticker]} ({ticker})",
        help="Each faint path is tinted by whether this reference instrument was bullish or bearish at that window's start month.",
    )
with ref_col2:
    regime_window = st.slider("Trend window (months)", 3, 24, 10)
with ref_col3:
    show_paths = st.selectbox(
        "Show paths",
        ["All starts", "Started bullish", "Started bearish", "Started unknown"],
    )

regime = classify_regime(prices_by_ticker[ref_ticker], window=regime_window)
regime_map = {date.strftime("%Y-%m"): label for date, label in regime["regime"].items()}
start_regimes = np.array([regime_map.get(start, "Unknown") for start in result.start_dates])

show_all = show_paths == "All starts"
path_mask = np.zeros(result.count, dtype=bool)
if show_all or show_paths == "Started bullish":
    path_mask |= start_regimes == "Bullish"
if show_all or show_paths == "Started bearish":
    path_mask |= start_regimes == "Bearish"
if show_all or show_paths == "Started unknown":
    path_mask |= start_regimes == "Unknown"
# Draw paths in chronological order of their start date.
path_order = sorted(np.where(path_mask)[0].tolist(), key=lambda idx: result.start_dates[idx])

legend_colors = {"Bullish": "#6aa86a", "Bearish": "#d07a7a", "Unknown": "#8c8c8c"}

# Reset playback whenever the underlying configuration changes.
config_sig = (
    years,
    ref_ticker,
    regime_window,
    show_paths,
    initial_capital,
    monthly_contribution,
    contribution_timing,
    data_start,
    rebalance,
    tuple(ticker for _, ticker in assets),
)
if st.session_state.get("spaghetti_config") != config_sig:
    st.session_state.spaghetti_config = config_sig
    st.session_state.spaghetti_shown = 0
    st.session_state.spaghetti_playing = False

chart_title = f"All rolling {years}-year portfolio paths ({result.count} windows)"
shown_regimes = start_regimes[path_order] if path_order else np.array([], dtype=object)

# Regime labels along the full price timeline, so each cohort's path can be
# summarized without slicing past the end of start_regimes.
all_regime_labels = regime["regime"].tolist()


def _path_regime_summary(idx: int) -> tuple[float, float]:
    path_labels = all_regime_labels[idx : idx + result.months]
    known = [label for label in path_labels if label != "Unknown"]
    bullish_share = (
        sum(label == "Bullish" for label in known) / len(known) if known else float("nan")
    )
    late = [label for label in path_labels[result.months // 2 :] if label != "Unknown"]
    late_bearish_share = (
        sum(label == "Bearish" for label in late) / len(late) if late else float("nan")
    )
    return bullish_share, late_bearish_share


path_regime_stats = {idx: _path_regime_summary(idx) for idx in path_order}


def build_spaghetti_figure(shown_count: int) -> go.Figure:
    """Draw the first shown_count paths (in start-date order) plus static highlights."""
    fig = go.Figure()
    for pos, idx in enumerate(path_order[:shown_count]):
        regime_label = start_regimes[idx]
        is_latest = pos == shown_count - 1
        bull_share, late_bear_share = path_regime_stats[idx]
        label = (
            f"Start {result.start_dates[idx]} ({regime_label})<br>"
            f"Path regime: {pct(bull_share)} bullish, "
            f"2nd half bearish {pct(late_bear_share)}<br>"
            f"End {result.end_dates[idx]}<br>"
            f"Ending value {money(result.final_values[idx])}<br>"
            f"Investment CAGR {pct(result.cagrs[idx])}"
        )
        fig.add_trace(
            go.Scattergl(
                x=axis,
                y=result.windows[idx],
                mode="lines",
                line=dict(
                    color=legend_colors[regime_label],
                    width=2.5 if is_latest else 1,
                ),
                opacity=1.0 if is_latest else 0.18,
                text=[label] * len(axis),
                hoverinfo="text",
                showlegend=False,
            )
        )

    # One legend entry per start-regime color (paths stay out of the legend).
    for regime_name, color in legend_colors.items():
        count = int(np.sum(shown_regimes == regime_name))
        if count:
            fig.add_trace(
                go.Scattergl(
                    x=[None],
                    y=[None],
                    mode="lines",
                    line=dict(color=color, width=3),
                    name=f"Started {regime_name.lower()} ({count})",
                    hoverinfo="skip",
                    legendrank=10 + list(legend_colors).index(regime_name),
                )
            )

    fig.add_trace(
        go.Scatter(
            x=axis,
            y=percentiles["p90"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            legendrank=20,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=axis,
            y=percentiles["p10"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(52, 152, 219, 0.18)",
            line=dict(width=0),
            name="10th–90th percentile band",
            hoverinfo="skip",
            legendrank=21,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=axis,
            y=percentiles["p50"],
            mode="lines",
            name="Median path",
            line=dict(color="#1f4e78", width=3),
            hovertemplate="Year %{x:.2f}<br>Median %{y:,.0f}<extra></extra>",
            legendrank=22,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=axis,
            y=result.windows[best],
            mode="lines",
            name=f"Best ({result.start_dates[best]})",
            line=dict(color="#2ca02c", width=2.5),
            hovertemplate=(
                f"Best start {result.start_dates[best]}<br>"
                "Year %{x:.2f}<br>"
                f"Value {currency}%{{y:,.0f}}<extra></extra>"
            ),
            legendrank=23,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=axis,
            y=result.windows[worst],
            mode="lines",
            name=f"Worst ({result.start_dates[worst]})",
            line=dict(color="#d62728", width=2.5),
            hovertemplate=(
                f"Worst start {result.start_dates[worst]}<br>"
                "Year %{x:.2f}<br>"
                f"Value {currency}%{{y:,.0f}}<extra></extra>"
            ),
            legendrank=24,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=axis,
            y=no_investment,
            mode="lines",
            name="No investment (cash only)",
            line=dict(color="#7f3c8d", width=2, dash="dot"),
            hovertemplate=(
                "No investment (cash only)<br>"
                "Year %{x:.2f}<br>"
                f"Value {currency}%{{y:,.0f}}<extra></extra>"
            ),
            legendrank=25,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[axis[0], axis[-1]],
            y=[result.initial_capital, result.initial_capital],
            mode="lines",
            name="Initial capital",
            line=dict(color="black", width=1.5, dash="dash"),
            hovertemplate=f"Initial capital {money(result.initial_capital)}<extra></extra>",
            legendrank=26,
        )
    )
    fig.update_layout(
        title=f"{chart_title} — {shown_count}/{len(path_order)} paths shown",
        xaxis_title="Years invested",
        yaxis_title=f"Portfolio value ({currency})",
        yaxis_tickprefix=currency,
        yaxis_separatethousands=True,
        hovermode="closest",
        legend=dict(orientation="v"),
        height=560,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def render_spaghetti_panel(key_suffix: str) -> None:
    shown = int(st.session_state.spaghetti_shown)
    playing = bool(st.session_state.spaghetti_playing)
    play_col, stop_col, _ = st.columns([1, 1, 3])
    with play_col:
        if st.button("▶ Play", key=f"spag_play_{key_suffix}"):
            st.session_state.spaghetti_shown = 0
            st.session_state.spaghetti_playing = True
            st.rerun()  # mount the auto-updating fragment
    with stop_col:
        if st.button("⏸ Stop", key=f"spag_stop_{key_suffix}", disabled=not playing):
            st.session_state.spaghetti_playing = False
            st.rerun()

    # Explicit status container — always visible, updates live during playback.
    with st.container(border=True):
        month_col, detail_col = st.columns([1, 3])
        if shown and shown <= len(path_order):
            idx = path_order[shown - 1]
            bull_share, late_bear_share = path_regime_stats[idx]
            path_label = (
                f"{pct(bull_share)} bullish"
                if np.isfinite(bull_share)
                else "Unknown"
            )
            month_col.metric("Current start month", result.start_dates[idx])
            detail_col.markdown(
                f"**Entry regime:** {start_regimes[idx]} · "
                f"**Path regime:** {path_label} of known months "
                f"(second-half bearish share {pct(late_bear_share)}) · "
                f"**Ending value:** {money(result.final_values[idx])} · "
                f"**Investment CAGR:** {pct(result.cagrs[idx])} · "
                f"**Path {shown} of {len(path_order)}**"
                + (
                    " · *Finished — press ▶ Play to replay*"
                    if shown == len(path_order) and not playing
                    else ""
                )
            )
        else:
            month_col.metric("Current start month", "—")
            detail_col.markdown(
                f"Press **▶ Play** to reveal {len(path_order)} paths in start-date order "
                f"({result.start_dates[path_order[0]]} → {result.start_dates[path_order[-1]]}), "
                "one every 0.15s."
            )

    st.plotly_chart(build_spaghetti_figure(shown), width="stretch")


@st.fragment
def spaghetti_idle() -> None:
    render_spaghetti_panel("idle")


@st.fragment(run_every="0.15s")
def spaghetti_playing() -> None:
    if st.session_state.spaghetti_shown < len(path_order):
        st.session_state.spaghetti_shown += 1
    else:
        st.session_state.spaghetti_playing = False
    render_spaghetti_panel("playing")


if st.session_state.spaghetti_playing:
    spaghetti_playing()
else:
    spaghetti_idle()

st.caption(
    "**Entry regime** is the reference instrument's regime at the cohort's start month. "
    "**Path regime** summarizes the whole holding period: the share of known-regime months "
    "that were Bullish (0% = all bearish, 100% = all bullish). **Second-half bearish share** "
    "is the fraction of months in the *last half* of the holding period (e.g. years 6–10 of a "
    "10-year cohort) that were Bearish — for DCA, late bearish months hurt more because most "
    "capital is invested by then. Click ▶ Play to reveal the paths in start-date order "
    "(0.15s per line; the newest path is solid, earlier ones fade to faint); ⏸ Stop halts. "
    "It does not loop; press Play again or change any input to restart."
)

st.markdown("**Distribution of ending values**")
bins = pd.cut(final, bins=min(30, max(5, result.count // 3)))
hist_df = pd.DataFrame({"bin": bins, "regime": start_regimes})
histogram = (
    hist_df.groupby(["bin", "regime"], observed=False)
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["Bullish", "Bearish", "Unknown"], fill_value=0)
)
histogram.index = [f"{money(interval.left)}–{money(interval.right)}" for interval in histogram.index]
histogram = histogram.loc[:, histogram.sum() > 0]
st.bar_chart(histogram, height=280, width="stretch", stack=True)
st.caption(
    "Bars are split by the reference instrument's regime at the window's start month. "
    "'Unknown' means there wasn't enough history to compute the trailing SMA yet "
    f"(the first {regime_window - 1} months for a {regime_window}-month window)."
)

st.markdown("**Does entry regime matter for DCA? (corrected inference)**")
st.caption(
    "Overlapping cohorts are not independent: two starts l months apart share k − l returns "
    "(k = "
    f"{result.months} months). Naive rank/t tests treat them as independent, so the tests below "
    "use Newey–West HAC standard errors, a block bootstrap of the base monthly tuples, and "
    "regime-blind placebo nulls."
)

with st.expander("Inference settings", expanded=False):
    boot_reps = st.slider("Bootstrap & placebo replicates", 100, 1_000, 400, 100)
    mean_block = st.slider(
        "Stationary bootstrap mean block (months)",
        max(6, regime_window),
        60,
        max(12, regime_window),
        help="Longer blocks preserve regime persistence (sticky bull/bear spells).",
    )
    show_lag_sensitivity = st.checkbox("Show HAC bandwidth sensitivity", value=False)

try:
    tuples = build_monthly_tuples(
        prices_by_ticker, portfolio.weights, rebalance, ref_ticker, regime_window
    )
    inference = run_regime_inference(
        tuples,
        months=result.months,
        initial_capital=initial_capital,
        monthly_contribution=monthly_contribution,
        contribution_timing="end" if contribution_timing.startswith("End") else "beginning",
        bootstrap_reps=boot_reps,
        mean_block_length=mean_block,
    )
except Exception as exc:
    st.info(f"Regime inference unavailable: {exc}")
else:
    def _fmt_inference_metric(metric: str, value: float) -> str:
        if metric in {"Bullish starts", "Bearish starts"}:
            return f"{value:.0f}"
        if "HAC t" in metric:
            return f"{value:.3f}"
        if "Placebo p" in metric or "HAC p" in metric:
            return f"{value:.4g}"
        if "SE" in metric:
            return money(float(value)) if abs(value) >= 1_000 else f"{value:,.2f}"
        return money(float(value))

    pivoted = inference.summary.set_index("strategy").T
    pivoted.index.name = "Metric"
    formatted_summary = pivoted.copy()
    for metric in formatted_summary.index:
        formatted_summary.loc[metric] = formatted_summary.loc[metric].map(
            lambda v, m=metric: _fmt_inference_metric(m, v)
        )
    st.dataframe(formatted_summary, width="stretch")
    st.caption(
        "H0: E[Y_t | S_t = Bullish] = E[Y_t | S_t = Bearish], where Y_t is the "
        f"{result.months}-month cohort ending value starting at month t. "
        f"Newey–West HAC uses Bartlett lag k − 1 = {inference.months - 1} months, which covers "
        "every overlapping pair. The block bootstrap resamples contiguous blocks of base monthly "
        f"(asset returns, S_t) tuples with mean length {mean_block} months, rebuilds the "
        f"{regime_window}-month SMA regime and the DCA/lump-sum paths inside each replicate, and "
        "gives sampling uncertainty for the spread (CI is not a test of H0). "
        "Placebos shift or shuffle regime labels (or draw unconditional cohorts of the same "
        f"sizes n_A = {inference.n_bullish}, n_B = {inference.n_bearish}) while leaving returns "
        "unchanged; the circular shift keeps sticky regime durations, so its p-value asks whether "
        "the observed spread beats what persistent regimes produce by coincidence."
    )

    if show_lag_sensitivity:
        st.markdown("**HAC bandwidth sensitivity**")
        lag_display = inference.lag_sensitivity.copy()
        for column in ("Entry spread", "HAC SE"):
            lag_display[column] = lag_display[column].map(money)
        for column in ("HAC t", "HAC p"):
            lag_display[column] = lag_display[column].map(lambda v: f"{v:.4g}")
        st.dataframe(lag_display, hide_index=True, width="stretch")

    dist_fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            f"DCA: block-bootstrap Δ ({boot_reps} reps)",
            f"Lump-sum: block-bootstrap Δ ({boot_reps} reps)",
            "DCA: regime-blind placebo Δ (circular shift)",
            "Lump-sum: regime-blind placebo Δ (circular shift)",
        ],
    )
    for col_index, strategy in enumerate(["DCA", "Lump-sum"], start=1):
        observed_delta = float(
            inference.summary.loc[
                inference.summary["strategy"] == strategy, "Entry spread (bullish - bearish)"
            ].iloc[0]
        )
        dist_fig.add_trace(
            go.Histogram(
                x=inference.bootstrap_delta[strategy],
                name=f"{strategy} bootstrap",
                marker_color="#1f4e78",
                opacity=0.65,
                nbinsx=35,
                hovertemplate="Δ " + currency + "%{x:,.0f}<br>Replicates %{y}<extra></extra>",
            ),
            row=1,
            col=col_index,
        )
        dist_fig.add_trace(
            go.Histogram(
                x=inference.placebo_delta[strategy]["Circular regime shift (sticky)"],
                name=f"{strategy} placebo",
                marker_color="#8c8c8c",
                opacity=0.65,
                nbinsx=35,
                hovertemplate="Placebo Δ " + currency + "%{x:,.0f}<br>Replicates %{y}<extra></extra>",
            ),
            row=2,
            col=col_index,
        )
        for row_index in (1, 2):
            dist_fig.add_vline(
                x=observed_delta,
                line_color="#d62728",
                line_width=2,
                row=row_index,
                col=col_index,
            )
    dist_fig.update_layout(
        height=520,
        barmode="overlay",
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    dist_fig.update_xaxes(tickprefix=currency, separatethousands=True)
    dist_fig.update_yaxes(title_text="Replicates")
    st.plotly_chart(dist_fig, width="stretch")

    st.markdown("**Entry regime vs path regime (DCA and lump-sum side by side)**")
    path_pivot = inference.entry_vs_path.pivot(
        index=["model", "term"], columns="strategy", values=["coefficient", "HAC t", "HAC p"]
    )
    path_display = pd.DataFrame(
        {
            strategy: [
                f"{money(float(path_pivot[('coefficient', strategy)].iloc[i]))} "
                f"(HAC t {path_pivot[('HAC t', strategy)].iloc[i]:.2f}, "
                f"p {path_pivot[('HAC p', strategy)].iloc[i]:.3f})"
                for i in range(len(path_pivot))
            ]
            for strategy in ["DCA", "Lump-sum"]
        },
        index=path_pivot.index,
    )
    st.dataframe(path_display, width="stretch")
    st.caption(
        "Entry bullish is a 0/1 dummy for S_t at the cohort's start; path bullish share is the "
        "fraction of known-regime months over the k-month path (its coefficient is the move from "
        "an all-bearish to an all-bullish path). Both use HAC lag k − 1. "
        "For DCA, a crash in the second half can hurt more than an entry crash because far more "
        "capital is invested by then — compare the DCA and lump-sum columns, and the second-half "
        f"bearish share: bullish starts {pct(inference.late_bearish_share['Bullish start'])}, "
        f"bearish starts {pct(inference.late_bearish_share['Bearish start'])}."
    )

    with st.expander("How to read these tests (plain English)", expanded=True):
        st.markdown(
            f"""
            **What is a cohort?** Pick one start month and hold for {result.months} months
            ({years} years). That is one cohort, with ending value $Y_t$. There are
            {result.count} overlapping cohorts; starts one month apart share
            {result.months - 1} months of returns, so they are **not** independent observations.

            **Entry vs path**
            - **Entry** is the regime $S_t$ at the *single start month*: `Bullish` = 1,
              `Bearish` = 0 (`Unknown` SMA warm-up months are skipped). It asks whether
              *starting* in a bullish month predicts a higher ending value.
            - **Path** is what happened over the *entire {years}-year holding period*,
              summarized as `path bullish share`: the fraction of known-regime months in the
              cohort that were Bullish (0 = all bearish, 1 = all bullish). Its coefficient is
              the dollar change from a fully bearish decade to a fully bullish one — divide by
              10 to read a +10 percentage-point change.

            **What does `model` mean?** It is the regression used to produce that row:
            - `Entry only`: $Y_t = \\alpha + \\beta \\cdot \\mathbf{{1}}(S_t = \\text{{Bullish}}) + \\varepsilon_t$.
              $\\beta$ is simply the bullish-start minus bearish-start average ending value,
              ignoring what happened afterwards.
            - `Path only`: $Y_t = \\alpha + \\gamma \\cdot \\text{{path\\_bullish\\_share}}_t + \\varepsilon_t$.
              Asks whether the overall bull/bear mix matters, regardless of the exact start month.
            - `Entry + path`: includes both. Here $\\beta$ is the *extra* effect of starting
              bullish **after accounting for the path that followed**. Because regimes are sticky,
              a bullish start is usually followed by a bullish decade; if $\\beta$ shrinks compared
              with `Entry only`, most of the apparent "entry effect" was actually the path.

            **DCA vs Lump-sum:** DCA adds a fixed amount every month, so most of the money is
            invested late — a crash in years 5–8 can hurt more than a crash in year 1. Lump-sum
            invests only the initial capital at entry, isolating the market path from the
            contribution schedule. Always read the two columns side by side before crediting
            $S_t$ for a later drawdown.

            **Reading a cell:** `amount (HAC t, p)` = estimated dollar effect, Newey–West
            $t$-statistic with Bartlett bandwidth $k - 1 = {inference.months - 1}$ months (so
            overlap covariance enters the standard error), and two-sided $p$-value. Roughly,
            $|t| \\gtrsim 2$ is a signal, but treat $p$-values as descriptive.

            **Bootstrap vs placebo:** the stationary block bootstrap resamples contiguous blocks
            of the *base monthly* tuples (asset returns + $S_t$), rebuilds the portfolio, SMA
            regime labels and DCA/lump-sum paths inside each replicate, and gives a 95% CI for
            the spread — sampling uncertainty, **not** a test of $H_0$. The placebo shifts or
            shuffles regime labels (or draws unconditional cohorts of the same
            $n_A = {inference.n_bullish}$, $n_B = {inference.n_bearish}$) while leaving returns
            untouched. The circular shift keeps sticky regime durations, so its $p$-value asks
            whether the observed spread beats what persistent regimes produce by coincidence.
            """
        )

st.subheader("Bullish / bearish regime (reference instrument)")
st.caption(
    f"Same reference as the path chart above ({ref_labels[ref_ticker]}, {regime_window}-month SMA)."
)
known = regime[regime["regime"] != "Unknown"]
bull_months = int((known["regime"] == "Bullish").sum())
bear_months = int((known["regime"] == "Bearish").sum())
total_known = bull_months + bear_months
bull_pct = bull_months / total_known if total_known else float("nan")

regime_fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    row_heights=[0.72, 0.28],
)

# Regime shading
shapes = []
start = None
current = None
prev_date = None
for date, row in regime.iterrows():
    label = row["regime"]
    if label != current:
        if current in {"Bullish", "Bearish"} and start is not None and prev_date is not None:
            color = "rgba(44,160,44,0.10)" if current == "Bullish" else "rgba(214,39,40,0.10)"
            for row_idx in (1, 2):
                shapes.append(dict(type="rect", xref="x", yref=f"y{row_idx} domain" if row_idx == 2 else "y domain",
                                   x0=start, x1=prev_date, y0=0, y1=1, fillcolor=color, line=dict(width=0), layer="below"))
        start = date
        current = label
    prev_date = date
if current in {"Bullish", "Bearish"} and start is not None and prev_date is not None:
    color = "rgba(44,160,44,0.10)" if current == "Bullish" else "rgba(214,39,40,0.10)"
    for row_idx in (1, 2):
        shapes.append(dict(type="rect", xref="x", yref=f"y{row_idx} domain" if row_idx == 2 else "y domain",
                           x0=start, x1=prev_date, y0=0, y1=1, fillcolor=color, line=dict(width=0), layer="below"))

regime_fig.add_trace(go.Scatter(x=regime.index, y=regime["price"], mode="lines", name="Monthly adjusted close", line=dict(color="#1f4e78", width=1.8)), row=1, col=1)
regime_fig.add_trace(go.Scatter(x=regime.index, y=regime["sma"], mode="lines", name=f"{regime_window}-month SMA", line=dict(color="#f39c12", width=1.5)), row=1, col=1)
# Legend proxies for shading
regime_fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="rgba(44,160,44,0.5)", width=10), name="Bullish (price >= SMA)"))
regime_fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="rgba(214,39,40,0.5)", width=10), name="Bearish (price < SMA)"))

regime_fig.add_trace(go.Scatter(x=regime.index, y=regime["drawdown"] * 100, mode="lines", name="Drawdown from peak", line=dict(color="#7f3c8d", width=1.3), showlegend=True), row=2, col=1)
regime_fig.add_hline(y=0, line_color="black", line_width=0.8, row=2, col=1)

regime_fig.update_layout(
    shapes=shapes,
    height=620,
    margin=dict(l=20, r=20, t=20, b=70),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
)
regime_fig.update_yaxes(type="log", title_text="Adjusted close (log scale)", row=1, col=1)
regime_fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
regime_fig.update_xaxes(title_text="Date", row=2, col=1)
st.plotly_chart(regime_fig, width="stretch")

st.caption(
    f"Classified months: {total_known} ({bull_months} bullish, {bear_months} bearish; "
    f"bullish {pct(bull_pct)} of classified months). "
    "Rule: bullish when monthly adjusted close is at or above its trailing "
    f"{regime_window}-month simple moving average, otherwise bearish. "
    "Drawdown is shown as extra context (distance from the running peak)."
)

with st.expander("Every window (CSV download)"):
    summary = pd.DataFrame(
        {
            "start": result.start_dates,
            "end": result.end_dates,
            "start_regime": start_regimes,
            "ending_value": final,
            "investment_cagr": result.cagrs,
            "total_contributed": result.total_contributed,
            "profit": result.profits,
        }
    )
    show_table(
        summary,
        "rolling_portfolio_windows.csv",
        {"ending_value": "money", "investment_cagr": "pct", "total_contributed": "money", "profit": "money"},
    )

explainer(
    "How this calculation works",
    r"""
    **Step 1 — build one portfolio wealth index.** Monthly adjusted closes from
    Yahoo Finance are aligned on their common dates. Weights are divided by their
    sum, so `1 / 1` means 50/50 and `0.5 / 0.5` means the same thing.

    - *Monthly rebalancing*: $r_{p,t} = \sum_i w_i r_{i,t}$ and
      $W_t = W_{t-1}(1 + r_{p,t})$. Weights stay constant.
    - *Buy and hold*: $W_t = \sum_i w_i P_{i,t}/P_{i,0}$. Weights drift with
      relative performance.

    **Step 2 — roll every overlapping window with contributions.** For each
    start month, take $m = 12 \times \text{years}$ monthly returns from the wealth
    index, set $B_0$ to the initial capital and add a fixed monthly amount $C$:

    $$
    B_t = B_{t-1}\,\frac{W_t}{W_{t-1}} + C \quad\text{(end of month)}
    $$

    or $B_t = (B_{t-1} + C)\,W_t/W_{t-1}$ for start-of-month contributions. Each
    grey spaghetti line is one historical start date; the dark lines and the
    shaded 10th–90th band summarize them. With contributions, a path can finish
    above the initial-capital line even when the investment return was poor.

    **Step 3 — keep savings and returns separate.** Investment CAGR uses only the
    market path, $(W_{\text{final}}/W_0)^{1/\text{years}} - 1$, while
    $\text{profit} = B_{\text{final}} - B_0 - C m$. *Best* and *worst* are ranked
    by ending value, so check the investment CAGR column too before concluding a
    window was genuinely good or bad.

    **Bull/bear chart (reference instrument).** The extra chart classifies a
    selected ticker's months with a simple trend rule:
    bullish when the adjusted close is at or above its trailing $N$-month simple
    moving average, bearish when below. This is a transparent diagnostic, not a
    market-timing model; it can flip late around turning points.

    **Caveats.** Windows overlap heavily and are not independent draws. The
    common history starts when the *last* selected instrument begins, so adding a
    short-history asset shortens the sample. Contributions are a fixed nominal
    amount (not inflation-adjusted). Rebalancing ignores fees, taxes and
    slippage, and past paths are descriptions of history, not forecasts.
    """,
)

st.caption("Source: `abc.py`, extended to weighted portfolios. Prices are cached for 24 hours.")

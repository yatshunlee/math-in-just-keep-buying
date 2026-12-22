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

fig = go.Figure()

def add_path_group(name: str, mask: np.ndarray, color: str, legend_rank: int) -> None:
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return
    xs: list[float | None] = []
    ys: list[float | None] = []
    hover: list[str | None] = []
    for idx in indices:
        regime_label = start_regimes[idx]
        label = (
            f"Start {result.start_dates[idx]} ({regime_label})<br>"
            f"End {result.end_dates[idx]}<br>"
            f"Ending value {money(result.final_values[idx])}<br>"
            f"Investment CAGR {pct(result.cagrs[idx])}"
        )
        xs.extend(axis.tolist())
        xs.append(None)
        ys.extend(result.windows[idx].tolist())
        ys.append(None)
        hover.extend([label] * len(axis))
        hover.append(None)
    fig.add_trace(
        go.Scattergl(
            x=xs,
            y=ys,
            mode="lines",
            name=f"{name} ({len(indices)})",
            line=dict(color=color, width=1),
            opacity=0.18,
            text=hover,
            hoverinfo="text",
            legendrank=legend_rank,
        )
    )

show_all = show_paths == "All starts"
if show_all or show_paths == "Started bullish":
    add_path_group("Started bullish", start_regimes == "Bullish", "#6aa86a", 10)
if show_all or show_paths == "Started bearish":
    add_path_group("Started bearish", start_regimes == "Bearish", "#d07a7a", 11)
if show_all or show_paths == "Started unknown":
    add_path_group("Started unknown", start_regimes == "Unknown", "#8c8c8c", 12)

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
    title=f"All rolling {years}-year portfolio paths ({result.count} windows)",
    xaxis_title="Years invested",
    yaxis_title=f"Portfolio value ({currency})",
    yaxis_tickprefix=currency,
    yaxis_separatethousands=True,
    hovermode="closest",
    legend=dict(orientation="v"),
    height=560,
    margin=dict(l=20, r=20, t=50, b=20),
)
st.plotly_chart(fig, width="stretch")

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

bull_ends = final[start_regimes == "Bullish"]
bear_ends = final[start_regimes == "Bearish"]
st.markdown("**Bullish-start vs bearish-start ending values (rank-based test)**")
if len(bull_ends) >= 1 and len(bear_ends) >= 1:
    u_stat, p_value = stats.mannwhitneyu(bull_ends, bear_ends, alternative="two-sided")
    n_bull = len(bull_ends)
    n_bear = len(bear_ends)
    median_diff = float(np.median(bull_ends) - np.median(bear_ends))
    # Common-language effect size: P(bullish window > bearish window) + 0.5*P(tie)
    rank_sum_bull = u_stat + n_bull * (n_bull + 1) / 2
    auc = u_stat / (n_bull * n_bear) if n_bull * n_bear else float("nan")
    test_stats = pd.DataFrame(
        [
            {"metric": "Bullish starts (count)", "value": f"{n_bull}"},
            {"metric": "Bearish starts (count)", "value": f"{n_bear}"},
            {"metric": "Bullish median ending value", "value": money(float(np.median(bull_ends)))},
            {"metric": "Bearish median ending value", "value": money(float(np.median(bear_ends)))},
            {"metric": "Median difference (bullish - bearish)", "value": money(median_diff)},
            {"metric": "Bullish mean ending value", "value": money(float(np.mean(bull_ends)))},
            {"metric": "Bearish mean ending value", "value": money(float(np.mean(bear_ends)))},
            {"metric": "Mann–Whitney U", "value": f"{u_stat:.1f}"},
            {"metric": "p-value (two-sided)", "value": f"{p_value:.4g}"},
            {"metric": "P(bullish > bearish)", "value": pct(auc)},
        ]
    )
    st.dataframe(test_stats, hide_index=True, width="stretch")
    st.caption(
        "Mann–Whitney U is a rank-based test (no normality assumption). "
        "P(bullish > bearish) is the probability a randomly picked bullish-start window ends above a randomly picked bearish-start one. "
        "Rolling windows overlap, so observations are not independent; treat p-values as descriptive, not strict significance."
    )
else:
    st.info("Need at least 1 bullish-start and 1 bearish-start window to compare groups.")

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

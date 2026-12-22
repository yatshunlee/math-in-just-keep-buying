"""Small shared UI helpers for the dashboard pages."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
import streamlit as st


def money(value: float, symbol: str | None = None) -> str:
    symbol = symbol or st.session_state.get("currency", "HK$")
    if value != value:  # NaN
        return "n/a"
    return f"{symbol}{value:,.0f}"


def compact_money(value: float, symbol: str | None = None) -> str:
    """Short currency label for KPI cards (e.g. HK$1.23M), keeping exact value in help."""
    symbol = symbol or st.session_state.get("currency", "HK$")
    if value != value:  # NaN
        return "n/a"
    sign = "-" if value < 0 else ""
    amount = abs(value)
    for suffix, divisor in [("B", 1e9), ("M", 1e6), ("k", 1e3)]:
        if amount >= divisor:
            number = f"{amount / divisor:,.2f}".rstrip("0").rstrip(".")
            return f"{sign}{symbol}{number}{suffix}"
    return f"{sign}{symbol}{amount:,.0f}"


def pct(value: float) -> str:
    return f"{value * 100:,.1f}%"


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def explainer(title: str, body: str) -> None:
    with st.expander(title, expanded=False):
        st.markdown(body)


def metrics(items: Iterable[tuple[str, str] | tuple[str, str, str]], per_row: int = 4) -> None:
    """Render KPI cards in a multi-row grid so labels and values stay readable.

    An optional third element is shown as a hover tooltip (use it for exact
    amounts when the displayed value is abbreviated).
    """
    cards = list(items)
    for start in range(0, len(cards), per_row):
        row = cards[start : start + per_row]
        columns = st.columns(len(row), gap="medium")
        for column, card in zip(columns, row):
            label, value, *rest = card
            with column:
                st.metric(label, value, help=rest[0] if rest else None)


def show_table(
    frame: pd.DataFrame,
    filename: str,
    formatters: dict[str, str] | None = None,
) -> None:
    """Render a dataframe with a CSV download button."""
    display = frame.copy()
    formatters = formatters or {}
    for column, kind in formatters.items():
        if column not in display:
            continue
        if kind == "money":
            display[column] = display[column].map(money)
        elif kind == "pct":
            display[column] = display[column].map(pct)

    st.dataframe(display, width="stretch", hide_index=True)
    st.download_button(
        "Download CSV",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def currency_selector() -> str:
    """Currency symbol used by all money formatters (stored in session state)."""
    st.session_state.setdefault("currency", "HK$")
    symbol = st.sidebar.text_input("Currency symbol", key="currency")
    return symbol or ""

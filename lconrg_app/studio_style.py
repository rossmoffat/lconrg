"""Presentation helpers for the native Studio, using Site v13 design tokens."""

from html import escape
from pathlib import Path

import streamlit as st

_STYLES = Path(__file__).with_suffix(".css")


def load_style() -> None:
    """Apply the Studio-only stylesheet; Classic does not load it."""
    st.html(_STYLES)


def masthead(example: bool) -> None:
    """Render the Studio brand and data provenance in one compact row."""
    badge = "Illustrative preview" if example else "Loaded portfolio"
    st.html(
        '<header class="studio-mast">'
        '<span class="studio-mark" aria-hidden="true"></span>'
        '<h1 aria-label="LCONRG Focus">LCONRG</h1>'
        '<span class="studio-wordmark">Studio <span>/ GB power</span></span>'
        f'<span class="studio-sample">{badge}</span></header>'
    )


def quote(label: str, value: float | None, unit: str, base: float | None) -> None:
    """Separate the figure, unit and signed movement without changing the result."""
    number = "Not available" if value is None else f"{value:,.2f}"
    accessible = number if value is None else f"£{number}/{unit}"
    status, direction = "No comparable pricing baseline", "flat"
    if value is not None and base is not None:
        difference = value - base
        status = "Matches baseline"
        if abs(difference) >= 0.005:
            direction = "up" if difference > 0 else "down"
            status = f"{difference:+,.2f} £/{unit} vs pricing baseline"
    unit_label = f"£/{unit}" if value is not None else ""
    st.html(
        '<div class="studio-quote">'
        f'<h2 class="studio-quote-label">{escape(label)}</h2>'
        f'<div class="studio-quote-number" data-value="{escape(accessible)}" '
        f'aria-label="{escape(accessible)}" role="group">'
        f'<strong aria-hidden="true">{escape(number)}</strong>'
        f'<span aria-hidden="true">{escape(unit_label)}</span></div>'
        f'<p class="studio-quote-move {direction}">{escape(status)}</p></div>'
    )


def scope_chip(message: str) -> None:
    """Render a quiet scope label without a full-width alert panel."""
    st.html(f'<p class="studio-scope">{escape(message)}</p>')


def field_strip(scenario: str, rows: list[tuple[str, float | None, str]]) -> None:
    """Render an accessible, fixed-order comparison with decorative bars."""
    values = [value for _, value, _ in rows if value is not None]
    ceiling = max([1.0, *values])
    show_bars = bool(values) and min(values) >= 0
    items = []
    for name, value, status in rows:
        item_class = ' class="selected"' if status == "Selected" else ""
        position = (
            f'<span class="studio-field-track" aria-hidden="true">'
            f'<i style="width:{value / ceiling:.3%}"></i></span>'
            if show_bars and value is not None
            else ""
        )
        shown = escape(status) if value is None else f"{value:,.2f}"
        items.append(
            f"<li{item_class}><span>{escape(name)}"
            f"{'<small> · Selected</small>' if status == 'Selected' else ''}</span>"
            f"{position}<strong>{shown}</strong></li>"
        )
    st.html(
        f'<section class="studio-field"><p>{escape(scenario)} scenario</p>'
        f'<h2 aria-label="Generation cost · {escape(scenario)}">'
        "Generation cost <small>£/MWh</small></h2>"
        f'<ul>{"".join(items)}</ul><p class="studio-field-caveat">Different '
        "operating roles are not capacity-equivalent.</p></section>"
    )


def breakdown(parts: dict[str, float], unit: str, *, stacked: bool = False) -> None:
    """Show signed component values; only stack non-negative components."""
    colors = ("#13654f", "#718d7f", "#b2c7b6", "#d8e5d9", "#aac567", "#c8d8ad")
    total = sum(parts.values())
    bars = stacked and total > 0 and all(value >= 0 for value in parts.values())
    segments, rows = [], []
    for index, (name, value) in enumerate(parts.items()):
        color = colors[index % len(colors)]
        swatch = ""
        if bars:
            segments.append(
                f'<i style="width:{value / total:.5%};background:{color}"></i>'
            )
            swatch = f'<i aria-hidden="true" style="background:{color}"></i>'
        rows.append(f"<div><dt>{swatch}{escape(name)}</dt><dd>{value:,.4f}</dd></div>")
    stack = (
        f'<div class="studio-stack" aria-hidden="true">{"".join(segments)}</div>'
        if bars
        else ""
    )
    st.html(
        f'<p class="studio-breakdown-unit">{escape(unit)}</p>{stack}'
        f'<dl class="studio-breakdown">{"".join(rows)}</dl>'
    )

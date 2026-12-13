"""Presentation helpers for the native Studio, using Site v13 design tokens."""

from pathlib import Path

import streamlit as st

from .studio_theme import DEFAULT_THEME, StudioTheme, theme_css

_STYLES = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")


def load_style(theme: StudioTheme | None = None) -> None:
    """Apply the Studio-only stylesheet; Classic does not load it."""
    st.html(f"<style>{_STYLES}\n{theme_css(theme or DEFAULT_THEME)}</style>")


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

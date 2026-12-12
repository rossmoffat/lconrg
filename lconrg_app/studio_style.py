"""Local, scoped visual system for the opt-in Studio workspace."""

from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st

# A keyed Streamlit container exposes the documented st-key- CSS class.
# Limit the rules to authored headings, panels and native focusable controls.
# The app-wide Streamlit theme, especially the Classic view, stays untouched.
_STUDIO_CSS = """
<style>
.st-key-studio_root {
  --studio-pine: #124a3a;
  --studio-chalk: #f4f3eb;
  --studio-sage: #dce8dd;
  --studio-focus-ring: #177457;
  font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI",
    sans-serif;
  font-variant-numeric: lining-nums tabular-nums;
  min-inline-size: 0;
}
.st-key-studio_root :is(h1, h2, h3) {
  text-wrap: balance;
  overflow-wrap: anywhere;
  letter-spacing: -0.027em;
  font-weight: 700;
}
.st-key-studio_root h1 {
  padding-block: 0;
  font-size: clamp(1.65rem, 3.1vw, 2.7rem);
  line-height: 1.12;
}
.st-key-studio_root :is(h2, h3) {
  line-height: 1.2;
}
.st-key-studio_root :where(.st-key-studio_hero, .st-key-studio_metric) {
  border: 1px solid var(--studio-sage);
  border-inline-start: 0.24rem solid var(--studio-pine);
  border-radius: 0.9rem;
  padding: clamp(0.65rem, 1.6vw, 1.15rem);
  min-inline-size: 0;
}

.st-key-studio_root .st-key-studio_hero [role="status"] {
  color: inherit;
  font-size: 0.86rem;
  margin-block: 0;
}
.st-key-studio_root .st-key-studio_metric [data-testid="stMetricValue"] {
  font-weight: 710;
  letter-spacing: -0.045em;
  font-size: clamp(1.8rem, 4vw, 3.75rem);
  font-variant-numeric: tabular-nums;
}
@media (prefers-color-scheme: light) {
  .st-key-studio_root .st-key-studio_hero {
    background: linear-gradient(105deg, #edf3e9, #f8f8f1);
    color: #173b2f;
  }
  .st-key-studio_root .st-key-studio_metric {
    background: #fcfdf8;
  }
  .st-key-studio_root .st-key-studio_metric [data-testid="stMetricValue"] {
    color: var(--studio-pine);
  }
}

.st-key-studio_root :where(.st-key-studio_panel, .st-key-studio_evidence) {
  border-block-start: 1px solid var(--studio-sage);
  padding-block-start: 0.8rem;
  min-inline-size: 0;
}
.st-key-studio_root :where(
  a, button, input, select, summary, [role="combobox"]
):focus-visible {
  outline: 0.16rem solid var(--studio-focus-ring);
  outline-offset: 0.16rem;
}
.st-key-studio_root .studio-kicker {
  margin-block: 0 0.3rem;
  font-size: 0.79rem;
  font-weight: 700;
  letter-spacing: 0.11em;
  line-height: 1.45;
  text-transform: uppercase;
  overflow-wrap: anywhere;
  color: var(--studio-pine);
  background: var(--studio-chalk);
  border-inline-start: 0.2rem solid var(--studio-pine);
  padding: 0.42em 0.72em;
  border-radius: 0.3rem;
  inline-size: fit-content;
  max-inline-size: 100%;
}
@media (prefers-reduced-motion: reduce) {
  .st-key-studio_root :where(*, *::before, *::after) {
    scroll-behavior: auto !important;
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
  }
}
@media (prefers-color-scheme: dark) {
  .st-key-studio_root { --studio-focus-ring: #29a782; }
}
@media (forced-colors: active) {
  .st-key-studio_root {
    --studio-pine: CanvasText;
    --studio-sage: GrayText;
    --studio-focus-ring: Highlight;
  }
  .st-key-studio_root .studio-kicker {
    background: Canvas;
    color: CanvasText;
  }
}
</style>
"""


@contextmanager
def studio_theme() -> Iterator[None]:
    """Render Studio within its own visual scope, without changing Classic."""
    with st.container(key="studio_root"):
        st.html(_STUDIO_CSS)
        yield


def studio_kicker() -> None:
    """Render the static Studio brand strapline above the active view."""
    st.html('<p class="studio-kicker">LCONRG Studio · Decision workspace</p>')

"""Scoped, responsive visual system for the opt-in Studio workspace."""

from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st

# Streamlit's keyed container classes isolate Studio from Classic. Native
# widgets retain keyboard handling, labels, and the unstyled browser fallback.
_STUDIO_CSS = """
<style>
[data-testid="stMain"]:has(.st-key-studio_root) {
  background: #f1f0e8;
}
[data-testid="stMain"]:has(.st-key-studio_root) .block-container {
  max-width: 75rem;
  padding-top: 3.85rem;
}
.st-key-studio_root {
  --studio-pine: #125344;
  --studio-ink: #152d26;
  --studio-muted: #496257;
  --studio-paper: #fffdf7;
  --studio-sage: #d7dfd3;
  --studio-track: #e6ebe3;
  --studio-bar: #7d9b89;
  --studio-accent: #d7f287;
  --studio-focus-ring: #177457;
  --studio-delta-canvas: #e5eee3;
  --studio-delta-warm: #f4e5d6;
  --studio-delta-warm-ink: #873c1e;
  color: var(--studio-ink);
  font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI",
    sans-serif;
  font-variant-numeric: lining-nums tabular-nums;
  min-inline-size: 0;
}
.st-key-studio_root [data-testid="stVerticalBlock"] {
  gap: .62rem;
}
.st-key-studio_root :is(h1, h2, h3) {
  color: var(--studio-ink);
  text-wrap: balance;
  overflow-wrap: anywhere;
  letter-spacing: -0.028em;
}
.st-key-studio_hero {
  padding: .3rem 0 .55rem;
  border-bottom: 1px solid var(--studio-sage);
}
.st-key-studio_root .studio-brand-kicker {
  background: var(--studio-accent);
  border-radius: .3rem;
  color: #183520;
  font-weight: 750;
  font-size: .68rem;
  letter-spacing: .095em;
  padding: .28rem .45rem;
}
.st-key-studio_root .st-key-studio_hero h1 {
  font-size: clamp(1.55rem, 2.5vw, 2.45rem);
  line-height: 1.04;
  margin: 0;
  padding: .1rem 0 0;
}
.st-key-studio_root .st-key-studio_decision {
  background: var(--studio-paper);
  color: var(--studio-ink);
  border: 1px solid var(--studio-sage);
  border-radius: .9rem;
  padding: clamp(.75rem, 2.2vw, 1.55rem);
  min-inline-size: 0;
}
.st-key-studio_root .st-key-studio_selectors [data-baseweb="select"] > div {
  border-radius: .55rem;
}
.st-key-studio_root :is(
  .st-key-studio_metric,.st-key-studio_panel,.st-key-studio_compare
) h3 {
  font-size: clamp(.95rem, 1.4vw, 1.15rem);
  line-height: 1.2;
  margin: 0;
  padding: 0;
}
.st-key-studio_root .st-key-studio_metric [data-testid="stMetricValue"] > div {
  color: var(--studio-ink);
  font-weight: 760;
  line-height: 1.01;
  letter-spacing: -.055em;
  font-size: clamp(2rem, 4.5vw, 4.1rem);
  font-variant-numeric: lining-nums tabular-nums;
}
.st-key-studio_root .studio-delta {
  width: fit-content;
  max-width: 100%;
  margin: 0;
  padding: .24rem .6rem;
  border-radius: 999px;
  color: var(--studio-pine);
  background: var(--studio-delta-canvas);
  font-size: .82rem;
  font-weight: 650;
  overflow-wrap: anywhere;
}
.st-key-studio_root .studio-delta--higher {
  color: var(--studio-delta-warm-ink);
  background: var(--studio-delta-warm);
}
.st-key-studio_root .st-key-studio_panel {
  border-inline-start: 1px solid var(--studio-sage);
  padding-inline-start: clamp(.6rem, 1.8vw, 1.4rem);
  min-inline-size: 0;
}
.st-key-studio_root .st-key-studio_panel [role="slider"] {
  background-color: var(--studio-pine);
}
.st-key-studio_root :is(.st-key-studio_compare,.st-key-studio_evidence) {
  border-block-start: 1px solid var(--studio-sage);
  margin-block-start: .3rem;
  padding-block-start: .85rem;
  min-inline-size: 0;
}
.st-key-studio_root .studio-bars {
  list-style: none;
  display: grid;
  gap: .27rem;
  margin: 0;
  padding: 0;
}
.st-key-studio_root .studio-bar {
  display: grid;
  grid-template-columns: minmax(8rem, 1.1fr) minmax(2.5rem, 4fr) max-content;
  align-items: center;
  gap: clamp(.45rem, 1.8vw, 1rem);
  min-height: 2.1rem;
  padding-inline: .4rem;
  border-radius: .35rem;
  color: var(--studio-ink);
}
.st-key-studio_root .studio-bar.is-selected {
  background: var(--studio-delta-canvas);
  font-weight: 680;
}
.st-key-studio_root .studio-bar-label {
  overflow-wrap: anywhere;
}
.st-key-studio_root .studio-bar-label small {
  color: var(--studio-muted);
  display: inline-block;
  margin-inline-start: .45rem;
  font-size: .69rem;
  font-weight: 500;
}
.st-key-studio_root .studio-bar-track {
  position: relative;
  height: .47rem;
  background: var(--studio-track);
  border-radius: 999px;
}
.st-key-studio_root .studio-bar-track::before {
  position: absolute;
  content: "";
  inset-block: 0;
  left: var(--zero);
  border-left: 1px solid var(--studio-muted);
}
.st-key-studio_root .studio-bar-track i {
  position: absolute;
  inset-block: 0;
  left: var(--from);
  width: var(--span);
  border-radius: 999px;
  background: var(--studio-bar);
}
.st-key-studio_root .is-selected .studio-bar-track i {
  background: var(--studio-pine);
}
.st-key-studio_root .studio-bar-value {
  text-align: end;
  font-size: .83rem;
  white-space: nowrap;
}
.st-key-studio_root .st-key-studio_status p {
  color: var(--studio-muted);
  font-size: .82rem;
}
.st-key-studio_root :where(
  a, button, input, select, summary, [role="combobox"]
):focus-visible {
  outline: .16rem solid var(--studio-focus-ring);
  outline-offset: .16rem;
}
@media (max-width: 640px) {
  [data-testid="stMain"]:has(.st-key-studio_root) .block-container {
    padding: 3.75rem .85rem 2rem;
  }
  .st-key-studio_root .st-key-studio_panel {
    border-inline-start: 0;
    border-block-start: 1px solid var(--studio-sage);
    padding: .7rem 0 0;
  }
  .st-key-studio_root .studio-bar {
    grid-template-columns: minmax(4.2rem, 1fr) minmax(1.25rem, 1fr) max-content;
    padding-inline: .28rem;
    gap: .35rem;
    font-size: .78rem;
  }
  .st-key-studio_root .studio-bar-label small {
    display: block;
    margin: 0;
  }
  .st-key-studio_root .studio-bar-value {
    font-size: .73rem;
  }
}
@media (prefers-reduced-motion: reduce) {
  .st-key-studio_root :where(*, *::before, *::after) {
    scroll-behavior: auto !important;
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
  }
}
@media (prefers-color-scheme: dark) {
  [data-testid="stMain"]:has(.st-key-studio_root) { background: #151d19; }
  .st-key-studio_root {
    --studio-pine: #a6ddbd;
    --studio-ink: #edf2e9;
    --studio-muted: #b8cbbf;
    --studio-paper: #202d27;
    --studio-sage: #43574c;
    --studio-track: #384c41;
    --studio-bar: #82a999;
    --studio-focus-ring: #9cdfb8;
    --studio-delta-canvas: #2e473a;
    --studio-delta-warm: #553b2c;
    --studio-delta-warm-ink: #ffdebd;
  }
}
@media (forced-colors: active) {
  .st-key-studio_root {
    --studio-pine: CanvasText;
    --studio-ink: CanvasText;
    --studio-muted: CanvasText;
    --studio-paper: Canvas;
    --studio-sage: GrayText;
    --studio-focus-ring: Highlight;
  }
  .st-key-studio_root .studio-bar-track i { forced-color-adjust: none; }
}
</style>
"""


@contextmanager
def studio_theme() -> Iterator[None]:
    """Render Studio within its visual scope, leaving Classic untouched."""
    with st.container(key="studio_root"):
        st.html(_STUDIO_CSS)
        yield

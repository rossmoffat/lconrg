"""Serve the real Studio entry point with a test-only synthetic workload."""

from os import environ
from pathlib import Path
from runpy import run_path

import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import StopException

from lconrg_app.focus import start_workspace
from qa.studio_data import FUELLED, benchmark_portfolio

if "studio_qa_cold_import_ms" not in st.session_state:
    portfolio, elapsed_ms = benchmark_portfolio()
    start_workspace(portfolio, fuelled=FUELLED)
    st.session_state.studio_qa_cold_import_ms = elapsed_ms
    st.session_state.studio_focus_enabled = True

try:
    default_app = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    entry_point = environ.get("LCONRG_QA_ENTRY_POINT", str(default_app))
    run_path(entry_point, run_name="__main__")
except StopException:
    # The actual preview entry point uses st.stop() to avoid rendering Classic.
    pass
st.caption(
    "QA fixture: 10 technologies × 8 scenarios; "
    f"cold server staged import {st.session_state.studio_qa_cold_import_ms:.3f} ms"
)

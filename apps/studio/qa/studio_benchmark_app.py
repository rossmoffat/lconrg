"""Serve the real Studio entry point with a test-only synthetic workload."""

from os import environ
from pathlib import Path
from runpy import run_path
from time import perf_counter

import streamlit as st

from lconrg_app.focus import start_workspace
from lconrg_app.revisions import Edit, Workspace
from qa.studio_data import FUELLED, benchmark_portfolio


class TimedWorkspace(Workspace):
    """Measure the real calculation and commit without modifying the app."""

    def apply(self, edit: Edit) -> bool:
        """Record the time spent in the workspace on this revision."""
        start = perf_counter()
        applied = super().apply(edit)
        elapsed = (perf_counter() - start) * 1000
        st.session_state.studio_qa_apply_timing = (self.revision_number, elapsed)
        return applied


if "studio_qa_cold_import_ms" not in st.session_state:
    portfolio, elapsed_ms = benchmark_portfolio()
    start_workspace(
        portfolio,
        fuelled=FUELLED,
        restored_workspace=TimedWorkspace(portfolio, fuelled_technologies=FUELLED),
    )
    st.session_state.studio_qa_cold_import_ms = elapsed_ms
    st.session_state.studio_focus_enabled = True

st.caption(
    "QA fixture: 10 technologies × 8 scenarios; "
    f"cold server staged import {st.session_state.studio_qa_cold_import_ms:.3f} ms"
)

if timing := st.session_state.get("studio_qa_apply_timing"):
    revision, elapsed = timing
    st.caption(f"QA apply revision {revision}: {elapsed:.3f} ms")

# The real entry point calls st.stop() once the preview is rendered.
default_app = Path(__file__).resolve().parents[1] / "streamlit_app.py"
entry_point = environ.get("LCONRG_QA_ENTRY_POINT", str(default_app))
run_path(entry_point, run_name="__main__")

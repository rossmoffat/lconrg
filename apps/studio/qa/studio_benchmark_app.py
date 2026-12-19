"""Serve the real Studio entry point with a test-only synthetic workload."""

from collections.abc import Callable
from os import environ
from pathlib import Path
from runpy import run_path
from time import perf_counter
from typing import Any, NoReturn
from unittest.mock import patch

import streamlit as st

from lconrg_app import focus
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


rerun_started = perf_counter()
if "studio_qa_cold_import_ms" not in st.session_state:
    portfolio, elapsed_ms = benchmark_portfolio()
    focus.start_workspace(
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

mount_focus = focus.mount_focus
stop = st.stop
focus_handoff: tuple[int, float] | None = None


def _timed_callback(callback: Callable[[], None]) -> Callable[[], None]:
    def run() -> None:
        before = st.session_state.get("studio_qa_apply_timing")
        started = perf_counter()
        callback()
        elapsed = (perf_counter() - started) * 1000
        after = st.session_state.get("studio_qa_apply_timing")
        if after is not None and after != before:
            st.session_state.studio_qa_callback_timing = (after[0], elapsed)

    return run


def _mount_focus(data: dict[str, Any], on_action: Callable[[], None]) -> object:
    global focus_handoff
    revision = st.session_state.studio_workspace.revision_number
    focus_handoff = (revision, (perf_counter() - rerun_started) * 1000)
    return mount_focus(data, _timed_callback(on_action))


def _stop() -> NoReturn:
    total_ms = (perf_counter() - rerun_started) * 1000
    callback = st.session_state.get("studio_qa_callback_timing")
    if callback and focus_handoff and callback[0] == focus_handoff[0]:
        revision, callback_ms = callback
        st.caption(
            f"QA phases revision {revision}: callback {callback_ms:.3f} ms, "
            f"Focus handoff {focus_handoff[1]:.3f} ms, rerun {total_ms:.3f} ms"
        )
    stop()


# The real entry point calls st.stop() once the preview is rendered.
default_app = Path(__file__).resolve().parents[1] / "streamlit_app.py"
entry_point = environ.get("LCONRG_QA_ENTRY_POINT", str(default_app))
with patch.object(focus, "mount_focus", _mount_focus), patch.object(st, "stop", _stop):
    run_path(entry_point, run_name="__main__")

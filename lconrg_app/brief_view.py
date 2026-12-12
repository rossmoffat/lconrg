"""Streamlit delivery controls for immutable Studio decision briefs."""

from collections.abc import Callable

import streamlit as st
from streamlit.components.v1 import html as preview_html

from .brief import render_brief
from .evaluation import CaseEvaluation, ValidCase
from .portfolio import Portfolio
from .snapshot import (
    MAX_SNAPSHOT_BYTES,
    Snapshot,
    export_cli_case,
    export_ledger,
    freeze_snapshot,
    load_snapshot,
    reopen_snapshot,
)


def _downloads(snapshot: Snapshot) -> None:
    doc = render_brief(snapshot)
    st.caption(
        f"Frozen revision {snapshot.details()['revision']} · "
        f"{snapshot.content_hash[:12]}"
    )
    if st.checkbox("Preview frozen brief", key="studio_brief_preview"):
        preview_html(doc, height=795, scrolling=True)
    columns = st.columns(2)
    columns[0].download_button(
        "Download printable brief",
        doc,
        file_name="studio-brief.html",
        mime="text/html",
    )
    columns[1].download_button(
        "Download replay snapshot",
        snapshot.data,
        file_name="studio-snapshot.json",
        mime="application/json",
    )
    columns[0].download_button(
        "Download effective CLI case",
        export_cli_case(snapshot),
        file_name="studio-case.json",
        mime="application/json",
    )
    columns[1].download_button(
        "Download frozen ledger",
        export_ledger(snapshot),
        file_name="studio-ledger.csv",
        mime="text/csv",
    )


def _reopen(on_reopen: Callable[[Portfolio], None]) -> None:
    upload = st.file_uploader(
        "Reopen a snapshot as a draft",
        type=["json"],
        key="studio_brief_upload",
    )
    if upload is None or not st.button(
        "Open as new working draft", key="studio_brief_open"
    ):
        return
    try:
        if upload.size > MAX_SNAPSHOT_BYTES:
            raise ValueError("Invalid or oversized Studio snapshot.")
        snapshot = load_snapshot(upload.getvalue())
    except ValueError as exc:
        st.error(str(exc))
    else:
        # Callback may rerun the app. The verified upload is now the frozen copy;
        # reopening it only forks the working draft.
        st.session_state["studio_brief_frozen"] = snapshot
        on_reopen(reopen_snapshot(snapshot))
        st.success("Opened as a working draft. The frozen snapshot is unchanged.")


def render_brief_panel(
    active: CaseEvaluation,
    *,
    revision_number: int,
    comparator: ValidCase | None = None,
    comparability: bool | None = None,
    active_label: str | None = None,
    comparator_label: str | None = None,
    active_role: str | None = None,
    comparator_role: str | None = None,
    on_reopen: Callable[[Portfolio], None] | None = None,
) -> None:
    """Show optional freeze, preview, local export and reopen controls."""
    with st.expander("Decision Brief"):
        context = st.text_area(
            "Decision context (optional)", max_chars=1500, key="studio_brief_context"
        )
        if st.button(
            "Freeze this revision",
            disabled=not isinstance(active, ValidCase),
            key="studio_brief_freeze",
        ) and isinstance(active, ValidCase):
            try:
                st.session_state["studio_brief_frozen"] = freeze_snapshot(
                    active,
                    revision_number=revision_number,
                    comparator=comparator,
                    comparability=comparability,
                    active_label=active_label,
                    comparator_label=comparator_label,
                    active_role=active_role,
                    comparator_role=comparator_role,
                    context=context,
                )
            except ValueError as exc:
                st.error(str(exc))
        frozen = st.session_state.get("studio_brief_frozen")
        if isinstance(frozen, Snapshot):
            _downloads(frozen)
        if on_reopen is not None:
            _reopen(on_reopen)

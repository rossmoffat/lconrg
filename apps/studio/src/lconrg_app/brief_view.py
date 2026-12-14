"""Decision-first Streamlit delivery controls for immutable briefs."""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from .brief import frozen_cost_table, render_brief
from .evaluation import CaseEvaluation, ValidCase
from .focus_metrics import focus_metrics
from .portfolio import CaseKey, Portfolio
from .snapshot import (
    MAX_SNAPSHOT_BYTES,
    Snapshot,
    export_cli_case,
    export_ledger,
    freeze_snapshot,
    load_snapshot,
    reopen_snapshot,
)
from .studio_finance import price_basis


@dataclass(frozen=True)
class _BriefSelection:
    workspace_id: str | None
    key: CaseKey
    revision: int
    pricing_revision: int | None
    delivery_year: int | None
    peer: CaseKey | None


def _present_working(
    active: CaseEvaluation,
    pricing: ValidCase | None,
    selection: _BriefSelection,
    label: str,
) -> None:
    st.markdown("#### Working case")
    st.text(label)
    if not isinstance(active, ValidCase):
        st.warning("This case does not have a valid working result to freeze.")
        return
    result = focus_metrics(active, selection.delivery_year)
    cols = st.columns(3)
    cols[0].metric("Working LCOE", f"£{result.lcoe:,.2f}/MWh")
    dispatch = (
        f"£{result.srmc:,.2f}/MWh" if result.srmc is not None else "Not available"
    )
    cols[1].metric("Working SRMC", dispatch)
    cols[2].metric("Working annualised fixed cost", f"£{result.fixed:,.2f}/kW/year")
    if pricing is not None:
        basis = price_basis(active) or "Monetary basis unconfirmed"
        st.caption(
            f"Pricing baseline R{selection.pricing_revision or 0:02d} · "
            f"£{pricing.result.lcoe_gbp_per_mwh:,.2f}/MWh · {basis}"
        )


def _preview(snapshot: Snapshot) -> None:
    data = snapshot.details()
    st.markdown(f"#### Frozen decision · R{data['revision']:02d}")
    st.text(data["active"]["label"])
    if context := data["context"]:
        st.markdown("**Decision context**")
        st.text(context)
    else:
        st.caption("No decision context was recorded.")
    if (table := frozen_cost_table(data)) is None:
        st.metric(
            "Frozen levelised cost", f"£{data['active']['result']['lcoe']:,.2f}/MWh"
        )
    else:
        description, rows = table
        st.caption(description)
        st.table(
            pd.DataFrame(
                rows, columns=["Measure", "Pricing baseline", "Frozen", "Change"]
            ),
            border="horizontal",
        )
    st.caption(f"Snapshot SHA-256 · {snapshot.content_hash[:12]}")


def _downloads(snapshot: Snapshot, *, fresh: bool) -> None:
    number = snapshot.details()["revision"]
    st.download_button(
        "Download printable brief" if fresh else f"Download frozen R{number:02d}",
        render_brief(snapshot),
        file_name=f"studio-brief-r{number:02d}.html",
        mime="text/html",
        type="primary" if fresh else "secondary",
        on_click="ignore",
    )
    with st.expander("Technical exports"):
        st.caption(f"These files reproduce frozen R{number:02d}, not the working case.")
        st.download_button(
            "Download replay snapshot",
            snapshot.data,
            file_name="studio-snapshot.json",
            mime="application/json",
            on_click="ignore",
        )
        st.download_button(
            "Download effective CLI case",
            export_cli_case(snapshot),
            file_name="studio-case.json",
            mime="application/json",
            on_click="ignore",
        )
        st.download_button(
            "Download frozen ledger",
            export_ledger(snapshot),
            file_name="studio-ledger.csv",
            mime="text/csv",
            on_click="ignore",
        )


def _reopen(on_reopen: Callable[[Portfolio], None]) -> None:
    with st.expander("Reproduce a frozen case"):
        st.caption(
            "A replay snapshot reproduces one frozen case. It does not restore "
            "portfolio editing, shared gas and carbon controls, or undo history. "
            "Opening it replaces the current workspace. To continue your current "
            "analysis later, use Save working draft first."
        )
        upload = st.file_uploader(
            "Replay snapshot JSON",
            type=["json"],
            key="studio_brief_upload",
        )
        if upload is None or not st.button(
            "Open frozen case in Focus", key="studio_brief_open"
        ):
            return
        try:
            if upload.size > MAX_SNAPSHOT_BYTES:
                raise ValueError("Invalid or oversized Studio snapshot.")
            snapshot = load_snapshot(upload.getvalue())
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["studio_brief_frozen"] = snapshot
            st.session_state.pop("studio_brief_identity", None)
            on_reopen(reopen_snapshot(snapshot))


def _freeze_form(*, active: bool, fresh: bool) -> str | None:
    with st.form("studio_brief_note_form", enter_to_submit=False, border=False):
        context = st.text_area(
            "Decision context (optional)", max_chars=1500, key="studio_brief_context"
        )
        st.caption("Freeze saves the visible note and the current result together.")
        submitted = st.form_submit_button(
            "Freeze current revision",
            disabled=not active,
            key="studio_brief_freeze",
            type="secondary" if fresh else "primary",
        )
    return context if submitted else None


def _prepare_note(
    selection: _BriefSelection,
    frozen: Snapshot | None,
    identity: _BriefSelection | None,
) -> None:
    state = st.session_state
    note_target = (selection.workspace_id, selection.key)
    if state.get("studio_brief_note_target") != note_target:
        state.pop("studio_brief_context", None)
        state["studio_brief_note_target"] = note_target
    if (
        "studio_brief_context" not in state
        and frozen is not None
        and identity is not None
        and (identity.workspace_id, identity.key) == note_target
    ):
        state["studio_brief_context"] = frozen.details()["context"]


def render_brief_panel(
    active: CaseEvaluation,
    *,
    revision_number: int,
    workspace_id: str | None = None,
    comparator: ValidCase | None = None,
    comparability: bool | None = None,
    active_label: str | None = None,
    comparator_label: str | None = None,
    active_role: str | None = None,
    comparator_role: str | None = None,
    on_reopen: Callable[[Portfolio], None] | None = None,
    delivery_year: int | None = None,
    pricing_baseline: ValidCase | None = None,
    pricing_revision: int | None = None,
) -> None:
    """Show working and frozen decisions separately, with deliberate handoff."""
    selection = _BriefSelection(
        workspace_id,
        active.key,
        revision_number,
        pricing_revision,
        delivery_year,
        comparator.key if comparator else None,
    )
    frozen: Snapshot | None = st.session_state.get("studio_brief_frozen")
    identity = st.session_state.get("studio_brief_identity")
    is_active = isinstance(active, ValidCase)
    fresh = is_active and isinstance(frozen, Snapshot) and identity == selection
    st.subheader("Decision Brief")
    status = (
        f"Frozen R{frozen.details()['revision']:02d}"
        if isinstance(frozen, Snapshot)
        else "Nothing frozen yet"
    )
    st.markdown(f"**Working revision R{revision_number:02d} · {status}**")
    label = active_label or f"{active.key.technology_id} / {active.key.scenario_id}"
    _present_working(active, pricing_baseline, selection, label)
    if isinstance(frozen, Snapshot) and not fresh:
        st.warning(
            "The frozen file doesn't match this working revision, case or workspace. "
            "Freeze the current revision for a new printable brief; "
            "the earlier snapshot is unchanged."
        )

    _prepare_note(selection, frozen, identity)
    context = _freeze_form(active=is_active, fresh=fresh)
    if context is not None and isinstance(active, ValidCase):
        try:
            frozen = freeze_snapshot(
                active,
                revision_number=revision_number,
                comparator=comparator,
                comparability=comparability,
                active_label=active_label,
                comparator_label=comparator_label,
                active_role=active_role,
                comparator_role=comparator_role,
                context=context,
                delivery_year=delivery_year,
                pricing_baseline=pricing_baseline,
                pricing_revision=pricing_revision,
            )
        except ValueError as exc:
            st.error(f"Not frozen. The existing snapshot, if any, is unchanged. {exc}")
            fresh = False
        else:
            st.session_state["studio_brief_frozen"] = frozen
            st.session_state["studio_brief_identity"] = selection
            # Refresh the header/action hierarchy in the same submission.
            st.rerun()

    if isinstance(frozen, Snapshot):
        _preview(frozen)
        _downloads(frozen, fresh=fresh)
    if on_reopen is not None:
        _reopen(on_reopen)

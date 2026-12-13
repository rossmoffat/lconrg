"""Render the opt-in Studio workflow over one session-local workspace."""

from collections.abc import Set
from importlib import import_module
from importlib.util import find_spec

import pandas as pd
import streamlit as st

from .evaluation import (
    CaseEvaluation,
    InvalidCase,
    MissingCase,
    ValidCase,
    evaluate_case,
)
from .focus_drafts import MAX_DRAFT_BYTES, FocusDraft, dump_draft, load_draft
from .focus_evidence import render_evidence
from .focus_examples import (
    CCGT,
    ENGINES,
    SCENARIOS,
    TECHNOLOGIES,
    WIND,
    example_portfolio,
)
from .focus_import import CaseSource, render_intake
from .focus_metrics import focus_metrics, operating_years
from .focus_readout import render_calculation, render_readout
from .focus_workbench import render_workbench
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from .revisions import Edit, Revision, Workspace, driver_values
from .studio_finance import comparable, nominal_rate, price_basis
from .studio_style import field_strip, load_style, masthead


def _humanize(value: str) -> str:
    return value.replace("-", " ").replace("_", " ").strip().title()


def start_workspace(
    portfolio: Portfolio,
    *,
    fuelled: Set[TechnologyId],
    sources: dict[CaseKey, CaseSource] | None = None,
    example: bool = False,
    recovered: FocusDraft | None = None,
) -> None:
    """Install a loaded portfolio as a fresh workspace without global state."""
    keys = portfolio.keys()
    if not keys:
        raise ValueError("Load at least one technology and scenario.")
    workspace = Workspace(
        portfolio,
        fuelled_technologies=fuelled,
        restored_pricing=recovered.pricing if recovered else None,
        restored_working=recovered.working if recovered else None,
    )
    peer = None
    if recovered and recovered.peer:
        peer_key, peer_case, number = recovered.peer
        value = evaluate_case(Portfolio({peer_key: peer_case}), peer_key)
        if not isinstance(value, ValidCase):
            raise ValueError("Recovered peer comparator is invalid.")
        peer = (value, number)
    st.session_state.studio_portfolio = portfolio
    st.session_state.studio_workspace = workspace
    st.session_state.studio_working = st.session_state.studio_workspace.current
    st.session_state.studio_loaded = st.session_state.studio_workspace.pinned
    st.session_state.studio_fuelled = frozenset(fuelled)
    st.session_state.studio_sources = sources or {}
    st.session_state.studio_example = example
    st.session_state.studio_technology_labels = (
        dict(TECHNOLOGIES)
        if example
        else {
            key.technology_id: TECHNOLOGIES.get(
                key.technology_id, _humanize(key.technology_id)
            )
            for key in keys
        }
    )
    st.session_state.studio_scenario_labels = (
        dict(SCENARIOS)
        if example
        else {key.scenario_id: _humanize(key.scenario_id) for key in keys}
    )
    # Reset ephemeral driver drafts if a new portfolio happens to reuse case IDs.
    st.session_state.pop("studio_before_edit", None)
    st.session_state.studio_active = recovered.active if recovered else keys[0]
    st.session_state.studio_sync_selection = True
    st.session_state.studio_pin = peer
    st.session_state.pop("studio_draft_download", None)
    if recovered is not None:
        st.session_state.studio_delivery_selection = recovered.delivery_year
        st.session_state.studio_active_driver = recovered.driver
        st.session_state.studio_sync_delivery = True
        st.session_state.studio_sync_driver = True
    st.session_state.studio_change = (
        "Illustrative portfolio loaded."
        if example
        else ("Portfolio loaded. Edits start from its loaded baseline.")
    )


def _initialise() -> None:
    reopened: Portfolio | None = st.session_state.pop("studio_reopened", None)
    if reopened is not None:
        # The archived Brief has no verified gas-scope assertion.
        start_workspace(reopened, fuelled=frozenset())
        st.session_state.studio_view = "Focus"
    elif "studio_workspace" not in st.session_state:
        start_workspace(example_portfolio(), fuelled={CCGT, ENGINES}, example=True)


def _labels() -> tuple[dict[TechnologyId, str], dict[ScenarioId, str]]:
    return (
        st.session_state.studio_technology_labels,
        st.session_state.studio_scenario_labels,
    )


def _label(key: CaseKey) -> str:
    technologies, scenarios = _labels()
    return f"{technologies[key.technology_id]} / {scenarios[key.scenario_id]}"


def _pick_case() -> CaseKey:
    technologies, scenarios = _labels()
    active: CaseKey = st.session_state.studio_active
    if st.session_state.pop("studio_sync_selection", False) or (
        "studio_technology" not in st.session_state
    ):
        st.session_state.studio_technology = active.technology_id
        st.session_state.studio_scenario = active.scenario_id
    with st.container(key="studio_case_select"):
        technologies_column, scenarios_column = st.columns(2, gap="small")
    with technologies_column:
        tech: TechnologyId = st.selectbox(
            "Technology",
            list(technologies),
            format_func=technologies.__getitem__,
            key="studio_technology",
        )
    with scenarios_column:
        scenario: ScenarioId = st.selectbox(
            "Studio scenario",
            list(scenarios),
            format_func=scenarios.__getitem__,
            key="studio_scenario",
        )
    key = CaseKey(tech, scenario)
    st.session_state.studio_active = key
    return key


def _case_at(revision: Revision, key: CaseKey) -> CaseEvaluation:
    return revision.cases.get(key, MissingCase(key))


def _pin_for() -> tuple[ValidCase, int] | None:
    pin: tuple[ValidCase, int] | None = st.session_state.studio_pin
    if pin is not None:
        return pin
    first = next(
        (
            case
            for case in _loaded().cases.values()
            if isinstance(case, ValidCase) and price_basis(case) is not None
        ),
        None,
    )
    if first is not None:
        pin = (first, 0)
        st.session_state.studio_pin = pin
    return pin


def _pin_caption(pin: tuple[ValidCase, int] | None) -> str | None:
    if pin is None:
        return None
    case, rev = pin
    return (
        f"Pinned comparator: {_label(case.key)} · "
        f"£{case.result.lcoe_gbp_per_mwh:,.2f}/MWh · revision {rev}"
    )


def _working() -> Revision:
    revision: Revision = st.session_state.studio_working
    return revision


def _loaded() -> Revision:
    revision: Revision = st.session_state.studio_loaded
    return revision


def _comparison(revision: Revision, active: CaseEvaluation) -> None:
    technologies, scenarios = _labels()
    scenario = active.key.scenario_id
    order = list(technologies)
    if st.session_state.studio_example:
        # Keep the demonstration rows in the same fixed order as Site v13.
        first = (TechnologyId("onshore-wind"), CCGT, ENGINES)
        order = [tech for tech in first if tech in technologies] + [
            tech for tech in order if tech not in first
        ]
    cases = [_case_at(revision, CaseKey(tech, scenario)) for tech in order]
    anchor = (
        active
        if isinstance(active, ValidCase) and price_basis(active) is not None
        else next(
            (
                cell
                for cell in cases
                if isinstance(cell, ValidCase) and price_basis(cell)
            ),
            None,
        )
    )
    rows = []
    for cell in cases:
        eligible = (
            anchor is not None
            and isinstance(cell, ValidCase)
            and comparable(anchor, cell)
        )
        if eligible and isinstance(cell, ValidCase):
            status = "Selected" if cell.key == active.key else "Comparable"
            value = cell.result.lcoe_gbp_per_mwh
        else:
            value = None
            status = (
                "Not loaded"
                if isinstance(cell, MissingCase)
                else (
                    "Invalid"
                    if isinstance(cell, InvalidCase)
                    else "Monetary basis not comparable"
                )
            )
        rows.append((technologies[cell.key.technology_id], value, status))
    field_strip(scenarios[scenario], rows)


def _update(workspace: Workspace, previous: Revision, notice: str) -> None:
    revision = workspace.current
    st.session_state.studio_working = revision
    st.session_state.studio_before_edit = previous
    st.session_state.studio_change = notice
    st.session_state.pop("studio_draft_download", None)
    st.rerun()


def _apply(workspace: Workspace, edit: Edit) -> None:
    previous = _working()
    applied = workspace.apply(edit)
    if not applied:
        draft = workspace.draft
        message = f"Edit not applied: {draft.error}" if draft else "Edit not applied."
    else:
        changed = (
            len(workspace.current.changed_keys)
            if workspace.current.number != previous.number
            else 0
        )
        message = f"{changed} affected {'case' if changed == 1 else 'cases'}."
    _update(workspace, previous, message)


def _case_options(
    workspace: Workspace, active: CaseEvaluation, revision: Revision
) -> None:
    with st.expander("Case options"):
        st.button(
            "Pin selected case",
            key="studio_pin_selected",
            disabled=not isinstance(active, ValidCase) or price_basis(active) is None,
            on_click=_pin_active,
            args=(active, revision.number),
        )
        if st.button("Use working copy as pricing baseline", key="studio_rebase"):
            workspace.rebase()
            _update(workspace, revision, "Working copy locked as the pricing baseline.")
        if st.button("Reset to opening inputs", key="studio_reset"):
            workspace.reset()
            _update(
                workspace, revision, "Restored opening inputs and pricing baseline."
            )
        st.caption(
            "The peer pin is independent of the pricing baseline. "
            "Rebase and reset are undoable."
        )
        with st.expander("Model conventions"):
            st.write(
                "LCOE uses discounted lifetime cost and discounted net generation. "
                "Fixed cost uses discounted installed capacity-years. "
                "SRMC uses variable ledger costs for the selected period."
            )
            st.caption(
                "Price shifts are relative to the locked pricing baseline. Figures "
                "for different operating roles do not imply equivalent services."
            )


def _undo(workspace: Workspace, revision: Revision) -> None:
    if st.button("Undo last edit", key="studio_undo", disabled=not workspace.can_undo):
        undone = workspace.undo()
        notice = (
            "Restored the previous exact inputs and pricing baseline."
            if undone
            else "Discarded uncommitted input."
        )
        _update(workspace, revision, notice)


def _what_moved(active: CaseEvaluation, revision: Revision) -> None:
    prior: Revision | None = st.session_state.get("studio_before_edit")
    if prior is None or prior.number == revision.number:
        return
    st.subheader("What moved?")
    st.write(st.session_state.studio_change)
    if not revision.changed_keys:
        return
    st.caption("Scope: " + ", ".join(_label(key) for key in revision.changed_keys))
    before = _case_at(prior, active.key)
    if (
        isinstance(active, ValidCase)
        and isinstance(before, ValidCase)
        and comparable(active, before)
    ):
        st.write(
            f"Selected LCOE: £{before.result.lcoe_gbp_per_mwh:,.2f} → "
            f"£{active.result.lcoe_gbp_per_mwh:,.2f}/MWh."
        )
    if active.key not in revision.changed_keys:
        st.caption("The selected case is unchanged; the edit affected other cases.")


def _context(active: ValidCase) -> None:
    inputs = active.effective_inputs
    plant, finance = inputs.plant, inputs.financial
    load = driver_values(inputs, "load")
    loads = list(load.values())
    load_label = (
        f"{loads[0]:.1%}"
        if min(loads) == max(loads)
        else f"{min(loads):.1%}–{max(loads):.1%}"
    )
    end_year = plant.start_year + plant.lifetime_years - 1
    st.caption(
        f"{plant.capacity_mw:,.0f} MW net · {plant.efficiency:.1%} HHV · "
        f"{load_label} load · {plant.start_year}–{end_year} · "
        f"{nominal_rate(active):.2%} discount rate · discount base {finance.base_year} "
        f"· {price_basis(active) or 'Monetary basis unconfirmed'}."
    )


def _pin_active(active: CaseEvaluation, revision: int) -> None:
    if isinstance(active, ValidCase) and price_basis(active) is not None:
        st.session_state.studio_pin = (active, revision)


def _show_focus(workspace: Workspace) -> None:
    revision, pricing = _working(), workspace.pricing_baseline
    with st.container(key="studio_casebar"):
        case, state = st.columns([1.35, 1], gap="small")
        with case:
            key = _pick_case()
        active, base = _case_at(revision, key), _case_at(pricing, key)
        pin = _pin_for()
        with state:
            status, options = st.columns([1.25, 1], gap="small")
            with status:
                st.caption(
                    f"Working revision {revision.number} · "
                    f"Pricing baseline R{pricing.number:02d}"
                )
            with options:
                _case_options(workspace, active, revision)
    if isinstance(active, ValidCase) and isinstance(base, ValidCase):
        render_readout(
            active,
            base,
            pin[0] if pin else None,
            _label,
            known_unfuelled=st.session_state.studio_example
            and key.technology_id == WIND,
        )
    elif isinstance(active, MissingCase):
        st.info("Not loaded: no case was supplied for this technology and scenario.")
    elif isinstance(active, InvalidCase):
        st.error(f"Invalid: {active.error}")
    with st.container(key="studio_bridge"):
        change, inspect = st.columns([4, 1], gap="small")
        with change:
            _what_moved(active, revision)
        with inspect:
            st.button(
                "Inspect in Matrix", on_click=_open_matrix, key="studio_inspect_matrix"
            )
    with st.container(key="studio_workspace_layout"):
        controls, compare = st.columns([3, 1.12], gap=None)
    with controls:
        top, undo = st.columns([2, 1], gap="small")
        with top:
            st.subheader("Edit assumptions")
        with undo:
            _undo(workspace, revision)
        if (draft := workspace.draft) is not None and draft.error:
            st.error(f"Edit not applied: {draft.error}")
        if isinstance(base, ValidCase):
            fuelled = st.session_state.studio_fuelled
            eligible = tuple(
                pair
                for pair in revision.cases
                if pair.scenario_id == key.scenario_id and pair.technology_id in fuelled
            )
            render_workbench(
                active,
                base,
                revision,
                eligible,
                _label,
                lambda edit: _apply(workspace, edit),
            )
    with compare:
        _comparison(revision, active)
    if isinstance(active, ValidCase) and isinstance(base, ValidCase):
        render_calculation(active, base)
        with st.expander("Key assumptions"):
            _context(active)
        sources: dict[CaseKey, CaseSource] = st.session_state.studio_sources
        render_evidence(active, base, revision.number, source=sources.get(key))

    if caption := _pin_caption(pin):
        with st.expander("Pinned comparator"):
            st.caption(caption)
            if (
                isinstance(active, ValidCase)
                and pin
                and comparable(active, pin[0])
                and abs(nominal_rate(active) - nominal_rate(pin[0])) > 1e-10
            ):
                st.caption("Discount rates differ. Financing affects the comparison.")


def _open_matrix() -> None:
    st.session_state.studio_view = "Matrix"


def _matrix_costs(active: CaseKey) -> None:
    revision = _working()
    workspace: Workspace = st.session_state.studio_workspace
    base = workspace.pricing_baseline
    year: int | None = st.session_state.get("studio_delivery_selection")
    technologies, _ = _labels()
    st.subheader(
        f"Pricing baseline R{base.number:02d} → working R{revision.number:02d}"
    )
    st.caption(
        f"SRMC delivery period: {year}."
        if year is not None
        else "SRMC uses the first six operating years of each case."
    )
    metric = st.radio(
        "Cost measure",
        ("LCOE", "SRMC", "Annualised fixed cost"),
        horizontal=True,
        key="studio_matrix_focus_metric",
    )
    measure = {"LCOE": "lcoe", "SRMC": "srmc", "Annualised fixed cost": "fixed"}[metric]
    unit = "£/kW/year" if measure == "fixed" else "£/MWh net"
    rows = []
    for technology in technologies:
        key = CaseKey(technology, active.scenario_id)
        selected, previous = _case_at(revision, key), _case_at(base, key)
        now = then = change = None
        if isinstance(selected, ValidCase) and isinstance(previous, ValidCase):
            now = getattr(focus_metrics(selected, year), measure)
            then = getattr(focus_metrics(previous, year), measure)
            if now is not None and then is not None and comparable(selected, previous):
                change = now - then
        rows.append((technologies[technology], then, now, change))
    st.dataframe(
        pd.DataFrame(
            rows, columns=["Technology", f"Baseline ({unit})", "Working", "Change"]
        ),
        hide_index=True,
        width="stretch",
    )


def _show_matrix() -> None:
    matrix = import_module("lconrg_app.matrix")
    active: CaseKey = st.session_state.studio_active
    technologies, scenarios = _labels()
    new = matrix.render_matrix(
        _working(),
        active,
        technologies,
        scenarios,
        comparison=_pin_caption(_pin_for()),
    )
    if new != active:
        st.session_state.studio_active = new
        st.session_state.studio_sync_selection = True
    _matrix_costs(new)


def _reopen(portfolio: Portfolio) -> None:
    st.session_state.studio_reopened = portfolio
    st.rerun()


def _show_brief() -> None:
    brief = import_module("lconrg_app.brief_view")
    revision = _working()
    key: CaseKey = st.session_state.studio_active
    case = _case_at(revision, key)
    pin = _pin_for()
    comparator = pin[0] if pin else None
    workspace: Workspace = st.session_state.studio_workspace
    price_revision = workspace.pricing_baseline
    baseline = _case_at(price_revision, key)
    pricing_case = (
        baseline
        if isinstance(case, ValidCase) and isinstance(baseline, ValidCase)
        else None
    )
    year = st.session_state.get("studio_delivery_selection")
    if (
        not isinstance(case, ValidCase)
        or pricing_case is None
        or year not in operating_years(case)
    ):
        year = None
    brief.render_brief_panel(
        case,
        revision_number=revision.number,
        comparator=comparator,
        pricing_baseline=pricing_case,
        pricing_revision=price_revision.number if pricing_case else None,
        delivery_year=year,
        comparability=(
            comparable(case, comparator)
            if isinstance(case, ValidCase) and comparator is not None
            else None
        ),
        active_label=_label(key),
        comparator_label=_label(comparator.key) if comparator is not None else None,
        active_role="Generation cost; operating role not verified",
        comparator_role="Generation cost; operating role not verified",
        on_reopen=_reopen,
    )


def _portable_controls(workspace: Workspace) -> None:
    peer = _pin_for()
    period: int | None = st.session_state.get("studio_delivery_selection")
    driver: str | None = st.session_state.get("studio_active_driver")
    active: CaseKey = st.session_state.studio_active
    peer_context = (peer[0].key, peer[1]) if peer else None
    context = (_working().number, active, period, driver, peer_context)
    if st.session_state.get("studio_saved_context") != context:
        st.session_state.pop("studio_draft_download", None)
    with st.expander("Save or reopen a working draft"):
        st.caption(
            "Nothing is saved to a shared or server-side draft store. Refresh can "
            "clear the working session. Download a draft before leaving. The file "
            "contains opening inputs, pricing baseline and working portfolio; "
            "undo history and frozen Briefs are not included."
        )
        if st.button("Prepare portable draft", key="studio_prepare_draft"):
            try:
                opening, pricing, working = workspace.recovery_portfolios()
                st.session_state.studio_saved_context = context
                st.session_state.studio_draft_download = dump_draft(
                    FocusDraft(
                        opening,
                        pricing,
                        working,
                        st.session_state.studio_fuelled,
                        active,
                        period,
                        driver,
                        (peer[0].key, peer[0].effective_inputs, peer[1])
                        if peer
                        else None,
                    )
                )
            except ValueError as exc:
                st.error(str(exc))
        if "studio_draft_download" in st.session_state:
            st.download_button(
                "Download portable draft",
                st.session_state.studio_draft_download,
                "lconrg-focus-draft.json",
                mime="application/json",
                on_click="ignore",
            )
        uploaded = st.file_uploader(
            "Portable draft JSON", type=["json"], key="studio_draft_upload"
        )
        if uploaded is not None and st.button(
            "Replace working draft with upload", key="studio_restore_draft"
        ):
            try:
                if uploaded.size > MAX_DRAFT_BYTES:
                    raise ValueError("Draft is larger than the portable-file limit.")
                draft = load_draft(uploaded.getvalue())
                start_workspace(draft.opening, fuelled=draft.fuelled, recovered=draft)
            except (ValueError, TypeError, OverflowError, RuntimeWarning) as exc:
                st.error(str(exc))
            else:
                st.session_state.studio_change = (
                    "Recovered a portable draft. Undo history starts here."
                )
                st.rerun()


def _workspace_controls(workspace: Workspace) -> None:
    _portable_controls(workspace)
    pending = render_intake(
        st.session_state.studio_portfolio,
        example=st.session_state.studio_example,
        sources=st.session_state.studio_sources,
        fuelled=st.session_state.studio_fuelled,
    )
    if pending:
        start_workspace(
            pending.portfolio, fuelled=pending.fuelled, sources=pending.sources
        )
        st.rerun()


def render_focus() -> None:
    """Render Studio without affecting the separate Classic entry mode."""
    _initialise()
    workspace: Workspace = st.session_state.studio_workspace
    load_style()
    with st.container(key="studio_shell"):
        _render_studio(workspace)


def _render_studio(workspace: Workspace) -> None:
    masthead(st.session_state.studio_example)
    views = [
        view
        for view, module in (("Matrix", "matrix"), ("Brief", "brief_view"))
        if find_spec(f"lconrg_app.{module}") is not None
    ]
    with st.container(key="studio_nav"):
        mode = st.radio(
            "Studio view",
            ["Focus", *views],
            horizontal=True,
            key="studio_view",
            label_visibility="collapsed",
        )
    if mode == "Matrix":
        _show_matrix()
    elif mode == "Brief":
        _show_brief()
    else:
        _show_focus(workspace)
    with st.container(key="studio_footer"):
        _workspace_controls(workspace)
        st.caption(f"Last action: {st.session_state.studio_change}")
        if st.session_state.studio_example:
            st.caption("Illustrative portfolio · not a market forecast.")

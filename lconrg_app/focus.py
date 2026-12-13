"""Render the opt-in Studio workflow over one session-local workspace."""

from collections.abc import Set
from importlib import import_module
from importlib.util import find_spec
from typing import Any, cast
from uuid import uuid4

import pandas as pd
import streamlit as st

from .evaluation import (
    CaseEvaluation,
    InvalidCase,
    MissingCase,
    ValidCase,
    evaluate_case,
)
from .focus_attribution import (
    CostAttribution,
    MetricAttribution,
    cost_attribution,
    display_delta,
)
from .focus_component import driver_payload, mount_focus, validated_edit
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
from .focus_inputs import render_model_inputs
from .focus_metrics import focus_metrics, operating_years
from .focus_profile_editor import Driver, render_profile_edits
from .focus_readout import cost_payload, render_calculation
from .focus_refresh import load_refresh, save_refresh
from .focus_sources import (
    DESNZ_SCENARIOS,
    DESNZ_TECHNOLOGIES,
    SOURCE_EXPLANATIONS,
    SOURCE_LABELS,
    load_desnz_sample,
)
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from .revisions import Edit, Revision, Workspace, driver_values
from .studio_context import StudioContext
from .studio_finance import comparable, nominal_rate, price_basis
from .studio_style import load_style, masthead
from .studio_theme import DEFAULT_THEME, StudioTheme, theme_controls


def _humanize(value: str) -> str:
    return value.replace("-", " ").replace("_", " ").strip().title()


def start_workspace(
    portfolio: Portfolio,
    *,
    fuelled: Set[TechnologyId],
    sources: dict[CaseKey, CaseSource] | None = None,
    example: bool = False,
    recovered: FocusDraft | None = None,
    restored_workspace: Workspace | None = None,
    source_kind: str | None = None,
) -> None:
    """Install a loaded portfolio as a fresh workspace without global state."""
    keys = portfolio.keys()
    if not keys:
        raise ValueError("Load at least one technology and scenario.")
    workspace = restored_workspace or Workspace(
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
    st.session_state.studio_widget_epoch = uuid4().hex
    st.session_state.studio_widget_ack = None
    st.session_state.studio_widget_error = None
    st.session_state.studio_portfolio = portfolio
    st.session_state.studio_workspace = workspace
    st.session_state.studio_working = st.session_state.studio_workspace.current
    st.session_state.studio_loaded = st.session_state.studio_workspace.pinned
    st.session_state.studio_fuelled = frozenset(fuelled)
    st.session_state.studio_sources = sources or {}
    st.session_state.studio_example = example
    kind = source_kind or (
        "built-in" if example else "draft" if recovered else "uploaded"
    )
    st.session_state.studio_source_kind = kind
    tech_names = DESNZ_TECHNOLOGIES if kind == "desnz" else TECHNOLOGIES
    scenario_names = DESNZ_SCENARIOS if kind == "desnz" else SCENARIOS
    st.session_state.studio_technology_labels = {
        key.technology_id: tech_names.get(
            key.technology_id, _humanize(key.technology_id)
        )
        for key in keys
    }
    st.session_state.studio_scenario_labels = {
        key.scenario_id: scenario_names.get(key.scenario_id, _humanize(key.scenario_id))
        for key in keys
    }
    # Reset ephemeral driver drafts if a new portfolio happens to reuse case IDs.
    st.session_state.studio_active = recovered.active if recovered else keys[0]
    st.session_state.studio_sync_selection = True
    st.session_state.studio_pin = peer
    st.session_state.pop("studio_draft_download", None)
    if recovered is not None:
        st.session_state.studio_delivery_selection = recovered.delivery_year
        st.session_state.studio_active_driver = recovered.driver
        if recovered.theme is not None:
            st.session_state.studio_theme = StudioTheme.from_dict(recovered.theme)
    st.session_state.studio_change = (
        "Illustrative portfolio loaded."
        if example
        else ("Portfolio loaded. Edits start from its loaded baseline.")
    )


def _try_refresh_restore() -> bool:
    saved = load_refresh()
    if saved is None:
        if st.query_params.get("workspace"):
            st.session_state.studio_draft_status = (
                "Saved draft unavailable. You can reopen a portable draft below."
            )
        return False
    opening, pricing, working = saved.workspace.recovery_portfolios()
    context = StudioContext.from_bytes(saved.context, opening)
    recovered = FocusDraft(
        opening,
        pricing,
        working,
        saved.workspace.fuelled_technologies,
        context.active,
        context.delivery_year,
        context.driver,
        context.peer,
        context.theme,
    )
    start_workspace(
        opening,
        fuelled=recovered.fuelled,
        sources=context.sources,
        example=context.example,
        source_kind=context.source_kind,
        recovered=recovered,
        restored_workspace=saved.workspace,
    )
    st.session_state.studio_draft_status = "Draft restored"
    st.session_state.studio_change = "Restored working inputs and undo history."
    return True


def _initialise() -> None:
    reopened: Portfolio | None = st.session_state.pop("studio_reopened", None)
    if reopened is not None:
        # The archived Brief has no verified gas-scope assertion.
        start_workspace(reopened, fuelled=frozenset(), source_kind="brief")
        st.session_state.studio_view = "Focus"
    elif "studio_workspace" not in st.session_state and not _try_refresh_restore():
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
    if key != active:
        st.session_state.studio_widget_error = None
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


def _pin_detail(pin: tuple[ValidCase, int] | None) -> str | None:
    if pin is None:
        return None
    case, rev = pin
    return (
        f"{_label(case.key)} · "
        f"£{case.result.lcoe_gbp_per_mwh:,.2f}/MWh · revision {rev}"
    )


def _pin_caption(pin: tuple[ValidCase, int] | None) -> str | None:
    detail = _pin_detail(pin)
    return f"Pinned comparator: {detail}" if detail else None


def _working() -> Revision:
    revision: Revision = st.session_state.studio_working
    return revision


def _loaded() -> Revision:
    revision: Revision = st.session_state.studio_loaded
    return revision


def _comparison(
    revision: Revision, active: CaseEvaluation
) -> tuple[str, list[tuple[str, float | None, str]]]:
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
    return scenarios[scenario], rows


def _update(workspace: Workspace, notice: str) -> None:
    revision = workspace.current
    st.session_state.studio_working = revision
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
    _update(workspace, message)


def _case_options(
    workspace: Workspace, active: CaseEvaluation, revision: Revision
) -> None:
    with st.popover("Case options"):
        theme = _selected_theme()
        selected_theme = theme_controls(theme)
        if selected_theme != theme:
            st.session_state.studio_theme = selected_theme
            st.rerun()
        if detail := _pin_detail(_pin_for()):
            st.text(f"Currently comparing against: {detail}")
        st.button(
            "Set as comparison benchmark (peer)",
            key="studio_pin_selected",
            disabled=not isinstance(active, ValidCase) or price_basis(active) is None,
            on_click=_pin_active,
            args=(active, revision.number),
        )
        if st.button("Use working copy as pricing baseline", key="studio_rebase"):
            workspace.rebase()
            _update(workspace, "Working copy locked as the pricing baseline.")
        if st.button("Reset to opening inputs", key="studio_reset"):
            workspace.reset()
            _update(workspace, "Restored opening inputs and pricing baseline.")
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


def _undo(workspace: Workspace) -> None:
    undone = workspace.undo()
    notice = (
        "Restored the previous exact inputs and pricing baseline."
        if undone
        else "Discarded uncommitted input."
    )
    _update(workspace, notice)


def _metric_bridge(label: str, metric: MetricAttribution) -> list[str]:
    headline = (
        f"{label}: Baseline £{metric.baseline:,.2f} → "
        f"Working £{metric.working:,.2f}/MWh."
    )
    drivers = [
        f"{driver.label}: {driver.delta:+,.2f} £/MWh" for driver in metric.drivers
    ]
    return [
        headline,
        " · ".join([*drivers, f"Total vs baseline: {metric.delta:+,.2f} £/MWh"]),
    ]


def _movement(
    active: ValidCase, base: ValidCase, revision: int, anchor: int, year: int | None
) -> list[str]:
    context = (st.session_state.studio_widget_epoch, active.key, revision, anchor, year)
    cached = st.session_state.get("studio_attribution")
    bridge: CostAttribution | None
    if cached and cached[0] == context:
        bridge = cached[1]
    else:
        bridge = cost_attribution(base, active, year)
        st.session_state.studio_attribution = (context, bridge)
    if bridge is None or bridge.lcoe is None or not bridge.lcoe.drivers:
        return []
    rows = _metric_bridge("LCOE", bridge.lcoe)
    if bridge.srmc is not None and bridge.srmc.drivers:
        rows += _metric_bridge("SRMC", bridge.srmc)
    rows.append(
        "Compared with the locked pricing baseline. Drivers are applied in order "
        "(gas, carbon, load); interactions go to the later driver."
    )
    return rows


def _dispatch_widget_action(
    raw: object, data: dict[str, Any], workspace: Workspace, active: CaseEvaluation
) -> None:
    if not isinstance(raw, dict):
        return
    nonce = raw.get("nonce")
    if (
        not isinstance(nonce, str)
        or not 1 <= len(nonce) <= 100
        or nonce == st.session_state.studio_widget_ack
    ):
        return
    st.session_state.studio_widget_ack = nonce
    st.session_state.studio_widget_error = None
    kind, driver = raw.get("kind"), raw.get("driver")
    if raw.get("context") != data["context"]:
        st.session_state.studio_widget_error = (
            "Case changed. Review the edit and retry."
        )
    elif kind == "matrix":
        st.session_state.studio_next_view = "Matrix"
    elif kind == "undo" and workspace.can_undo:
        _undo(workspace)
    elif isinstance(active, ValidCase):
        _update_widget_selection(raw, data, workspace, active, kind, driver)
    st.rerun()


def _update_widget_selection(
    raw: dict[str, Any],
    data: dict[str, Any],
    workspace: Workspace,
    active: ValidCase,
    kind: object,
    driver: object,
) -> None:
    if kind == "delivery":
        year = raw.get("year")
        if year is None or (type(year) is int and year in operating_years(active)):
            st.session_state.studio_delivery_selection = year
        return
    if not isinstance(driver, str) or driver not in data["drivers"]:
        return
    if kind == "driver":
        st.session_state.studio_active_driver = driver
    elif kind in ("shift", "year"):
        try:
            edit = validated_edit(raw, active)
        except ValueError as exc:
            st.session_state.studio_widget_error = str(exc)
        else:
            st.session_state.studio_active_driver = driver
            _apply(workspace, edit)


def _widget_data(
    workspace: Workspace,
    active: CaseEvaluation,
    base: CaseEvaluation,
    pin: tuple[ValidCase, int] | None,
) -> dict[str, Any]:
    revision = _working()
    scenario, rows = _comparison(revision, active)
    key = active.key
    data: dict[str, Any] = {
        "context": [
            st.session_state.studio_widget_epoch,
            str(key.technology_id),
            str(key.scenario_id),
            revision.number,
            workspace.pricing_baseline.number,
        ],
        "ack": st.session_state.studio_widget_ack,
        "scenario": scenario,
        "comparison": rows,
        "movement": [],
        "theme": _selected_theme().tokens(),
        "undo": workspace.can_undo,
        "error": st.session_state.studio_widget_error,
        "quotes": [],
        "drivers": {},
    }
    if (draft := workspace.draft) is not None and draft.error:
        data["error"] = f"Edit not applied: {draft.error}"
    if isinstance(active, ValidCase) and isinstance(base, ValidCase):
        year = st.session_state.get("studio_delivery_selection")
        years = operating_years(active)
        if year not in years:
            year = None
            st.session_state.studio_delivery_selection = None
        fuelled = tuple(
            pair
            for pair in revision.cases
            if pair.scenario_id == key.scenario_id
            and pair.technology_id in st.session_state.studio_fuelled
        )
        drivers = driver_payload(active, base, fuelled, _label)
        driver = st.session_state.get("studio_active_driver")
        if driver not in drivers:
            driver = next(iter(drivers))
        st.session_state.studio_active_driver = driver
        data.update(
            movement=_movement(
                active, base, revision.number, workspace.pricing_baseline.number, year
            ),
            year=year,
            years=list(years),
            drivers=drivers,
            driver=driver,
            quotes=cost_payload(
                active,
                base,
                pin[0] if pin else None,
                _label,
                year,
                known_unfuelled=st.session_state.studio_example
                and key.technology_id == WIND,
            ),
        )
    return data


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
            with st.container(key="studio_case_status"):
                status, options = st.columns([1.25, 1], gap="small")
            with status:
                st.caption(
                    f"Working revision {revision.number} · "
                    f"Pricing baseline R{pricing.number:02d}"
                )
            with options:
                _case_options(workspace, active, revision)
    if isinstance(active, MissingCase):
        st.info("Not loaded: no case was supplied for this technology and scenario.")
    elif isinstance(active, InvalidCase):
        st.error(f"Invalid: {active.error}")
    data = _widget_data(workspace, active, base, pin)
    _dispatch_widget_action(mount_focus(data), data, workspace, active)
    if isinstance(active, ValidCase) and isinstance(base, ValidCase):
        if data.get("driver") in ("gas", "carbon", "load"):
            render_profile_edits(
                active,
                base,
                driver=cast(Driver, data["driver"]),
                epoch=st.session_state.studio_widget_epoch,
                revision_number=revision.number,
                on_edit=lambda edit: _apply(workspace, edit),
            )
        render_calculation(active, base)
        sources: dict[CaseKey, CaseSource] = st.session_state.studio_sources
        render_model_inputs(
            active,
            _case_at(_loaded(), key),
            st.session_state.studio_source_kind,
            sources.get(key),
        )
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
                change = display_delta(now, then)
        rows.append(
            (
                technologies[technology],
                f"{then:,.2f}" if then is not None else "—",
                f"{now:,.2f}" if now is not None else "—",
                f"{change:+,.2f}" if change is not None else "—",
            )
        )
    st.table(
        pd.DataFrame(
            rows, columns=["Technology", f"Baseline ({unit})", "Working", "Change"]
        ),
        border="horizontal",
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
        comparison=_pin_detail(_pin_for()),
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
    theme = _selected_theme().to_dict()
    context = (_working().number, active, period, driver, peer_context, theme)
    if st.session_state.get("studio_saved_context") != context:
        st.session_state.pop("studio_draft_download", None)
    with st.expander("Save or reopen a working draft"):
        st.caption(
            "Refresh recovery is short-lived and tied to this browser on the "
            "current app server. For longer-term use, download a portable draft. "
            "It contains inputs, the pricing baseline, selection and theme, but "
            "not undo history or frozen Briefs."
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
                        theme,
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


def _selected_theme() -> StudioTheme:
    return st.session_state.get("studio_theme", DEFAULT_THEME)


def _retain_draft(workspace: Workspace) -> None:
    state = st.session_state
    peer = _pin_for()
    context = StudioContext(
        state.studio_active,
        state.get("studio_delivery_selection"),
        state.get("studio_active_driver"),
        (peer[0].key, peer[0].effective_inputs, peer[1]) if peer else None,
        _selected_theme().to_dict(),
        state.studio_source_kind,
        state.studio_sources,
        state.studio_example,
    )
    try:
        status = save_refresh(workspace, context.to_bytes())
    except (ValueError, TypeError, OverflowError):
        status = "Could not auto-save this draft. Download it instead."
    if status is not None:
        state.studio_draft_status = status
    if state.get("studio_draft_status"):
        st.caption(state.studio_draft_status)


def render_focus() -> None:
    """Render Studio without affecting the separate Classic entry mode."""
    _initialise()
    workspace: Workspace = st.session_state.studio_workspace
    load_style(_selected_theme())
    with st.container(key="studio_shell"):
        _render_studio(workspace)


def _load_desnz() -> None:
    try:
        sample = load_desnz_sample()
        start_workspace(
            sample.portfolio,
            fuelled=sample.fuelled,
            sources=sample.sources,
            source_kind="desnz",
        )
    except (OSError, ValueError) as exc:
        st.session_state.studio_source_error = str(exc)
    else:
        st.session_state.pop("studio_source_error", None)


def _request_desnz() -> None:
    kind = st.session_state.get("studio_source_kind", "uploaded")
    if kind not in {"built-in", "desnz"} or _working().number > 0:
        st.session_state.studio_desnz_confirmation = True
    else:
        _load_desnz()


def _confirm_desnz() -> None:
    st.session_state.pop("studio_desnz_confirmation", None)
    _load_desnz()


def _source_controls() -> None:
    kind = st.session_state.get("studio_source_kind", "uploaded")
    st.caption(f"Data source: {SOURCE_LABELS.get(kind, SOURCE_LABELS['uploaded'])}")
    if explanation := SOURCE_EXPLANATIONS.get(kind):
        st.caption(explanation)
    st.button(
        "Load DESNZ sample data",
        key="studio_load_desnz",
        help="Replaces the working portfolio. Export any draft you want to keep first.",
        on_click=_request_desnz,
    )
    if st.session_state.get("studio_desnz_confirmation"):
        st.warning(
            "Loading the DESNZ sample will replace the current portfolio and edits. "
            "Save a draft first if you want to keep this work."
        )
        st.button("Replace workspace with DESNZ sample", on_click=_confirm_desnz)
        if st.button("Keep current workspace"):
            st.session_state.pop("studio_desnz_confirmation", None)
            st.rerun()
    if error := st.session_state.pop("studio_source_error", None):
        st.error(f"DESNZ sample data could not be loaded: {error}")


def _render_studio(workspace: Workspace) -> None:
    masthead(st.session_state.studio_example)
    _source_controls()
    views = [
        view
        for view, module in (("Matrix", "matrix"), ("Brief", "brief_view"))
        if find_spec(f"lconrg_app.{module}") is not None
    ]
    valid_views = {item.lower(): item for item in ("Focus", *views)}
    if view := st.session_state.pop("studio_next_view", None):
        st.session_state.studio_view = view
    elif "studio_view" not in st.session_state:
        st.session_state.studio_view = valid_views.get(
            st.query_params.get("view", "focus"), "Focus"
        )
    with st.container(key="studio_nav"):
        mode = st.radio(
            "Studio view",
            ["Focus", *views],
            horizontal=True,
            key="studio_view",
            label_visibility="collapsed",
        )
    if st.query_params.get("view") != mode.lower():
        st.query_params["view"] = mode.lower()
    if mode == "Matrix":
        _show_matrix()
    elif mode == "Brief":
        _show_brief()
    else:
        _show_focus(workspace)
    with st.container(key="studio_footer"):
        _workspace_controls(workspace)
        _retain_draft(workspace)
        st.caption(f"Last action: {st.session_state.studio_change}")
        if st.session_state.studio_example:
            st.caption("Illustrative portfolio · not a market forecast.")

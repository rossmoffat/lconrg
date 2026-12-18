"""Render the opt-in Studio workflow over one session-local workspace."""

from collections.abc import Mapping, Set
from importlib import import_module
from importlib.util import find_spec
from typing import Any, cast
from uuid import uuid4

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
)
from .focus_component import FOCUS_KEY, driver_payload, mount_focus, validated_edit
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
from .focus_import import CaseSource, ImportCommit, render_intake
from .focus_inputs import render_model_inputs
from .focus_metrics import operating_years
from .focus_profile_editor import Driver, render_profile_edits
from .focus_readout import cost_payload, render_calculation
from .focus_refresh import (
    WORKSPACE_PARAM,
    forget_refresh_binding,
    load_refresh,
    save_refresh,
)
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
from .studio_terms import revision_label
from .studio_theme import DEFAULT_THEME, StudioTheme, theme_controls


def _humanize(value: str) -> str:
    return value.replace("-", " ").replace("_", " ").strip().title()


def start_workspace(
    portfolio: Portfolio,
    *,
    fuelled: Set[TechnologyId],
    sources: Mapping[CaseKey, CaseSource] | None = None,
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
    st.session_state.pop("studio_pending_replace", None)
    st.session_state.pop("studio_stage_intent", None)
    st.session_state.pop("studio_staged_import", None)
    st.session_state.studio_widget_epoch = uuid4().hex
    st.session_state.studio_edit_method = "all"
    st.session_state.studio_widget_ack = None
    st.session_state.studio_widget_error = None
    st.session_state.studio_portfolio = portfolio
    st.session_state.studio_workspace = workspace
    st.session_state.studio_working = st.session_state.studio_workspace.current
    st.session_state.studio_loaded = st.session_state.studio_workspace.pinned
    st.session_state.studio_fuelled = frozenset(fuelled)
    st.session_state.studio_sources = dict(sources or {})
    st.session_state.studio_example = example
    kind = source_kind or (
        "built-in" if example else "draft" if recovered else "uploaded"
    )
    st.session_state.studio_source_kind = kind
    st.session_state.studio_has_appended_cases = kind in ("built-in", "desnz") and any(
        source.origin == "uploaded" for source in (sources or {}).values()
    )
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


def _missing_refresh_draft() -> bool:
    if WORKSPACE_PARAM in st.query_params:
        # The generic notice remains separate from a successful new auto-save.
        st.session_state.studio_draft_unavailable = True
        forget_refresh_binding()
    return False


def _try_refresh_restore() -> bool:
    saved = load_refresh()
    if saved is None:
        return _missing_refresh_draft()
    opening, pricing, working = saved.workspace.recovery_portfolios()
    try:
        context = StudioContext.from_bytes(saved.context, opening)
    except (ValueError, TypeError, KeyError, OverflowError):
        return _missing_refresh_draft()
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
        f"£{case.result.lcoe_gbp_per_mwh:,.2f}/MWh · {revision_label(rev)}"
    )


def _pin_caption(pin: tuple[ValidCase, int] | None) -> str | None:
    detail = _pin_detail(pin)
    return f"Comparison benchmark: {detail}" if detail else None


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


def _update(workspace: Workspace, notice: str, *, rerun: bool = True) -> None:
    revision = workspace.current
    st.session_state.studio_working = revision
    st.session_state.studio_change = notice
    st.session_state.pop("studio_draft_download", None)
    if rerun:
        st.rerun()


def _apply(workspace: Workspace, edit: Edit, *, rerun: bool = True) -> None:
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
    _update(workspace, message, rerun=rerun)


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
            st.text(f"Comparison benchmark: {detail}")
        st.button(
            "Set as comparison benchmark",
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
            "The comparison benchmark is a peer case. The pricing baseline "
            "is the starting point for edits to the selected case. "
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


def _movement_headline(metric: MetricAttribution) -> str:
    if not metric.delta:
        return "LCOE unchanged against the pricing baseline"
    direction = "+" if metric.delta > 0 else "−"
    headline = f"LCOE {direction}£{abs(metric.delta):,.2f}/MWh"
    if metric.drivers:
        primary = max(metric.drivers, key=lambda entry: abs(entry.delta))
        if (
            primary.delta * metric.delta > 0
            and abs(primary.delta) > sum(abs(row.delta) for row in metric.drivers) / 2
        ):
            headline += f", mainly {primary.label.lower()}"
    return headline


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
    rows = [_movement_headline(bridge.lcoe), *_metric_bridge("LCOE", bridge.lcoe)]
    if bridge.srmc is not None and bridge.srmc.drivers:
        rows += _metric_bridge("SRMC", bridge.srmc)
    rows.append(
        "Compared with the locked pricing baseline. Drivers are applied in order "
        "(gas, carbon, load); interactions go to the later driver."
    )
    return rows


def _apply_component_edit(
    data: dict[str, Any], workspace: Workspace, active: CaseEvaluation
) -> None:
    """Apply pricing edits before the incoming Streamlit run renders any output."""
    state = st.session_state
    component = state.get(FOCUS_KEY)
    raw = component.get("action") if isinstance(component, dict) else None
    if not isinstance(raw, dict) or raw.get("kind") not in ("shift", "year"):
        return
    nonce, driver = raw.get("nonce"), raw.get("driver")
    if (
        not isinstance(nonce, str)
        or not 1 <= len(nonce) <= 100
        or nonce == state.studio_widget_ack
    ):
        return
    state.studio_widget_ack = nonce
    state.studio_widget_error = None
    if (
        state.studio_workspace is not workspace
        or state.get("studio_view") != "Focus"
        or not state.get("studio_focus_enabled")
        or state.get("studio_sync_selection")
        or raw.get("context") != data["context"]
        or data["context"]
        != [
            state.studio_widget_epoch,
            str(state.get("studio_technology")),
            str(state.get("studio_scenario")),
            workspace.current.number,
            workspace.pricing_baseline.number,
        ]
    ):
        state.studio_widget_error = "Case changed. Review the edit and retry."
        return
    if not isinstance(active, ValidCase):
        return
    _commit_widget_edit(raw, data, workspace, active, driver, rerun=False)


def _commit_widget_edit(
    raw: dict[str, Any],
    data: dict[str, Any],
    workspace: Workspace,
    active: ValidCase,
    driver: object,
    *,
    rerun: bool,
) -> None:
    if not isinstance(driver, str) or driver not in data["drivers"]:
        return
    try:
        edit = validated_edit(raw, active)
    except ValueError as exc:
        st.session_state.studio_widget_error = str(exc)
    else:
        st.session_state.studio_active_driver = driver
        _apply(workspace, edit, rerun=rerun)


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
    if kind == "method":
        method = raw.get("method")
        if method in ("all", "range", "annual"):
            st.session_state.studio_edit_method = method
        return
    if not isinstance(driver, str) or driver not in data["drivers"]:
        return
    if kind == "driver":
        st.session_state.studio_active_driver = driver
    elif kind in ("shift", "year"):
        _commit_widget_edit(raw, data, workspace, active, driver, rerun=True)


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
        "case_label": _label(key),
        "edit_method": st.session_state.get("studio_edit_method", "all"),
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
        basis = price_basis(active)
        short_basis = (
            "Nominal GBP"
            if basis == "Flat nominal GBP per net MWh"
            else basis.removesuffix(" per net MWh")
            if basis
            else "Price basis unconfirmed"
        )
        data.update(
            price_basis=basis,
            price_basis_short=short_basis,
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
    metadata = active.result.pricing_metadata
    rate_basis = ""
    discount_base = str(finance.base_year)
    if metadata is not None and metadata.valuation_date is not None:
        rate_basis = f"{metadata.discount_rate_basis} "
        discount_base = metadata.valuation_date
    st.caption(
        f"{plant.capacity_mw:,.0f} MW net · {plant.efficiency:.1%} HHV · "
        f"{load_label} load · {plant.start_year}–{end_year} · "
        f"{nominal_rate(active):.2%} {rate_basis}discount rate · "
        f"discount base {discount_base} "
        f"· {price_basis(active) or 'Monetary basis unconfirmed'}."
    )

    if (pair := active.result.tariffs) is not None:
        st.caption(
            "Break-even · flat nominal "
            f"£{pair.flat_nominal_gbp_per_mwh:,.2f}/net MWh · "
            f"inflation-linked £{pair.inflation_linked_gbp_per_mwh:,.2f}/net MWh "
            f"({pair.reporting_price_date} prices)."
        )


def _pin_active(active: CaseEvaluation, revision: int) -> None:
    if isinstance(active, ValidCase) and price_basis(active) is not None:
        st.session_state.studio_pin = (active, revision)


def _affected_windows(
    revision: Revision, key: CaseKey, driver: Driver
) -> dict[str, tuple[int, int] | None]:
    targets = (
        (key,)
        if driver == "load"
        else tuple(
            pair
            for pair in revision.cases
            if pair.scenario_id == key.scenario_id
            and pair.technology_id in st.session_state.studio_fuelled
        )
    )
    windows = {}
    for pair in targets:
        result = _case_at(revision, pair)
        years = operating_years(result) if isinstance(result, ValidCase) else None
        windows[_label(pair)] = (years[0], years[-1]) if years else None
    return windows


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
                    f"Working revision {revision_label(revision.number)} · "
                    f"Pricing baseline {revision_label(pricing.number)}"
                )
            with options:
                _case_options(workspace, active, revision)
    if isinstance(active, MissingCase):
        st.info("Not loaded: no case was supplied for this technology and scenario.")
    elif isinstance(active, InvalidCase):
        st.error(f"Invalid: {active.error}")
    data = _widget_data(workspace, active, base, pin)
    action = mount_focus(data, lambda: _apply_component_edit(data, workspace, active))
    _dispatch_widget_action(action, data, workspace, active)
    if isinstance(active, ValidCase) and isinstance(base, ValidCase):
        if data["edit_method"] in ("range", "annual"):
            driver = cast(Driver, data["driver"])
            render_profile_edits(
                active,
                base,
                driver=driver,
                epoch=st.session_state.studio_widget_epoch,
                revision_number=revision.number,
                on_edit=lambda edit: _apply(workspace, edit),
                method=data["edit_method"],
                scope=data["drivers"][driver]["scope"],
                affected_cases=_affected_windows(revision, key, driver),
                on_undo=lambda: _undo(workspace),
                can_undo=workspace.can_undo,
                error=data.get("error"),
            )
        render_calculation(active, base)
        sources: dict[CaseKey, CaseSource] = st.session_state.studio_sources
        source = sources.get(key)
        source_kind = (
            source.origin
            if source and source.origin
            else st.session_state.studio_source_kind
        )
        render_model_inputs(active, _case_at(_loaded(), key), source_kind, source)
        render_evidence(active, base, revision.number, source=source)

    if caption := _pin_caption(pin):
        with st.expander("Comparison benchmark"):
            st.caption(caption)
            if (
                isinstance(active, ValidCase)
                and pin
                and comparable(active, pin[0])
                and abs(nominal_rate(active) - nominal_rate(pin[0])) > 1e-10
            ):
                st.caption("Discount rates differ. Financing affects the comparison.")


def _show_matrix(workspace: Workspace) -> None:
    matrix = import_module("lconrg_app.matrix")
    active: CaseKey = st.session_state.studio_active
    technologies, scenarios = _labels()
    new = matrix.render_matrix(
        _working(),
        active,
        technologies,
        scenarios,
        comparison=_pin_detail(_pin_for()),
        pricing=workspace.pricing_baseline,
        delivery_year=st.session_state.get("studio_delivery_selection"),
        is_desnz=st.session_state.studio_source_kind == "desnz",
    )
    if new != active:
        st.session_state.studio_active = new
        st.session_state.studio_sync_selection = True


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
        workspace_id=st.session_state.studio_widget_epoch,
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


def _working_draft(workspace: Workspace) -> bytes:
    opening, pricing, working = workspace.recovery_portfolios()
    state = st.session_state
    peer = _pin_for()
    return dump_draft(
        FocusDraft(
            opening,
            pricing,
            working,
            state.studio_fuelled,
            state.studio_active,
            state.get("studio_delivery_selection"),
            state.get("studio_active_driver"),
            (peer[0].key, peer[0].effective_inputs, peer[1]) if peer else None,
            _selected_theme().to_dict(),
            source_kind=state.studio_source_kind,
            sources=state.studio_sources,
            example=state.studio_example,
        )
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
    with st.expander(
        "Save or reopen a working draft",
        expanded=bool(st.session_state.get("studio_draft_unavailable")),
    ):
        st.markdown("**Reopen portable draft**")
        st.caption(
            "Refresh recovery is short-lived and tied to this browser on the "
            "current app server. For longer-term use, download a portable draft. "
            "It contains inputs, the pricing baseline, selection and theme, but "
            "not undo history or frozen Briefs."
        )
        if st.button("Save working draft", key="studio_prepare_draft"):
            try:
                data = _working_draft(workspace)
                st.session_state.studio_saved_context = context
                st.session_state.studio_draft_download = data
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
                start_workspace(
                    draft.opening,
                    fuelled=draft.fuelled,
                    sources=draft.sources,
                    source_kind=draft.source_kind,
                    example=draft.example,
                    recovered=draft,
                )
            except (ValueError, TypeError, OverflowError, RuntimeWarning) as exc:
                st.error(str(exc))
            else:
                st.session_state.pop("studio_draft_unavailable", None)
                st.session_state.studio_change = (
                    "Recovered a portable draft. Undo history starts here."
                )
                st.rerun()


def _append_import(workspace: Workspace, imported: ImportCommit) -> None:
    state = st.session_state
    workspace.append(imported.portfolio, fuelled_technologies=imported.fuelled)
    opening, _, _ = workspace.recovery_portfolios()
    state.studio_portfolio = opening
    state.studio_working = workspace.current
    state.studio_loaded = workspace.pinned
    state.studio_fuelled = workspace.fuelled_technologies
    state.studio_sources = imported.sources
    state.studio_has_appended_cases = True
    for key in imported.portfolio.keys():
        state.studio_technology_labels.setdefault(
            key.technology_id, _humanize(key.technology_id)
        )
        state.studio_scenario_labels.setdefault(
            key.scenario_id, _humanize(key.scenario_id)
        )
    state.studio_widget_epoch = uuid4().hex
    state.studio_widget_ack = None
    state.studio_widget_error = None
    state.pop("studio_draft_download", None)
    state.pop("studio_draft_unavailable", None)
    count = len(imported.portfolio.keys())
    state.studio_change = (
        f"Appended {count} {'case' if count == 1 else 'cases'} "
        "without changing existing edits or Undo history."
    )


def _replace_import(imported: ImportCommit) -> None:
    start_workspace(
        imported.portfolio, fuelled=imported.fuelled, sources=imported.sources
    )
    st.session_state.pop("studio_draft_unavailable", None)


def _confirm_replacement(workspace: Workspace, imported: ImportCommit) -> None:
    count = len(imported.portfolio.keys())
    st.warning(
        f"Replace the current portfolio with {count} staged "
        f"{'case' if count == 1 else 'cases'}? "
        "This discards current edits, the pricing baseline, peer and Undo history."
    )
    try:
        st.download_button(
            "Download working draft",
            _working_draft(workspace),
            "lconrg-focus-draft.json",
            mime="application/json",
            on_click="ignore",
            key="studio_save_before_replace",
        )
    except ValueError as exc:
        st.error(f"Could not prepare the working draft: {exc}")
    if st.button("Cancel replacement", key="studio_cancel_replace"):
        st.session_state.pop("studio_pending_replace", None)
        st.rerun()
    if st.button(
        "Replace portfolio and discard working changes",
        key="studio_confirm_replace",
    ):
        _replace_import(imported)
        st.session_state.pop("studio_pending_replace", None)
        st.rerun()


def _workspace_controls(workspace: Workspace) -> None:
    _portable_controls(workspace)
    pending = st.session_state.get("studio_pending_replace")
    imported = render_intake(
        st.session_state.studio_portfolio,
        example=st.session_state.studio_example,
        has_working_edits=workspace.revision_number > 0 or workspace.can_undo,
        confirmation_pending=pending is not None,
        sources=st.session_state.studio_sources,
        fuelled=st.session_state.studio_fuelled,
    )
    if pending is not None:
        _confirm_replacement(workspace, pending)
        return
    if imported is None:
        return
    if imported.append:
        try:
            _append_import(workspace, imported)
        except ValueError as exc:
            st.error(f"Could not append cases: {exc}")
            return
    elif workspace.revision_number > 0 or workspace.can_undo:
        st.session_state.studio_pending_replace = imported
    else:
        _replace_import(imported)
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
        if st.session_state.get("studio_draft_unavailable"):
            st.warning(
                "This draft isn’t available in this browser. "
                "You’re viewing a fresh example."
            )
            st.caption("To recover your work, open Reopen portable draft below.")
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
    st.session_state.studio_source_menu_version = (
        st.session_state.get("studio_source_menu_version", 0) + 1
    )
    if kind not in {"built-in", "desnz"} or _working().number > 0:
        st.session_state.studio_desnz_confirmation = True
    else:
        _load_desnz()


def _confirm_desnz() -> None:
    st.session_state.pop("studio_desnz_confirmation", None)
    _load_desnz()


def _source_controls() -> None:
    kind = st.session_state.get("studio_source_kind", "uploaded")
    source = SOURCE_LABELS.get(kind, SOURCE_LABELS["uploaded"])
    with st.container(key="studio_sourcebar"):
        label, menu = st.columns([3, 2], gap="small", vertical_alignment="center")
        with label:
            suffix = (
                " · plus imported cases"
                if st.session_state.get("studio_has_appended_cases")
                else ""
            )
            st.caption(f"Data source: {source}{suffix}")
        version = st.session_state.get("studio_source_menu_version", 0)
        with menu, st.container(key=f"studio_data_menu_{version}"):
            with st.popover("Data & sources"):
                if explanation := SOURCE_EXPLANATIONS.get(kind):
                    st.caption(explanation)
                st.button(
                    "Reload DESNZ sample data"
                    if kind == "desnz"
                    else "Load DESNZ sample data",
                    key="studio_load_desnz",
                    help=(
                        "Replaces the working portfolio. "
                        "Export any draft you want to keep first."
                    ),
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
    masthead()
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
        _show_matrix(workspace)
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

"""Render the opt-in Studio workflow over one session-local workspace."""

from collections.abc import Mapping, Sequence, Set
from contextlib import nullcontext
from html import escape
from importlib import import_module
from importlib.util import find_spec
from math import isfinite

import streamlit as st

from .evaluation import CaseEvaluation, InvalidCase, MissingCase, ValidCase
from .focus_evidence import render_evidence
from .focus_examples import (
    CCGT,
    ENGINES,
    SCENARIOS,
    TECHNOLOGIES,
    example_portfolio,
)
from .focus_import import CaseSource, render_intake
from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId
from .revisions import Edit, GasEdit, LoadEdit, Revision, Workspace
from .studio_finance import comparable, nominal_rate, price_basis


def _humanize(value: str) -> str:
    return value.replace("-", " ").replace("_", " ").strip().title()


def start_workspace(
    portfolio: Portfolio,
    *,
    fuelled: Set[TechnologyId],
    sources: dict[CaseKey, CaseSource] | None = None,
    example: bool = False,
) -> None:
    """Install a loaded portfolio as a fresh workspace without global state."""
    keys = portfolio.keys()
    if not keys:
        raise ValueError("Load at least one technology and scenario.")
    st.session_state.studio_portfolio = portfolio
    st.session_state.studio_workspace = Workspace(
        portfolio, fuelled_technologies=fuelled
    )
    st.session_state.studio_working = st.session_state.studio_workspace.current
    st.session_state.studio_loaded = st.session_state.studio_workspace.pinned
    st.session_state.studio_fuelled = frozenset(fuelled)
    st.session_state.studio_sources = sources or {}
    st.session_state.studio_example = example
    st.session_state.studio_technology_labels = (
        dict(TECHNOLOGIES)
        if example
        else {key.technology_id: _humanize(key.technology_id) for key in keys}
    )
    st.session_state.studio_scenario_labels = (
        dict(SCENARIOS)
        if example
        else {key.scenario_id: _humanize(key.scenario_id) for key in keys}
    )
    # Reset ephemeral driver drafts if a new portfolio happens to reuse case IDs.
    _clear_driver_versions()
    st.session_state.studio_active = keys[0]
    st.session_state.studio_sync_selection = True
    st.session_state.studio_pin = None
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
    technologies_column, scenarios_column = st.columns(2)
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


def _render_active(
    active: CaseEvaluation,
    pin: tuple[ValidCase, int] | None,
    revision: int,
) -> None:
    st.subheader(_label(active.key))
    st.caption(f"Working revision {revision}")
    if label := _pin_caption(pin):
        st.caption(label)
    if isinstance(active, MissingCase):
        st.info("Not loaded: no case was supplied for this technology and scenario.")
        return
    if isinstance(active, InvalidCase):
        st.error(f"Invalid: {active.error}")
        return
    basis = price_basis(active)
    st.metric(
        "Levelised cost of electricity",
        f"£{active.result.lcoe_gbp_per_mwh:,.2f}/MWh",
    )
    finance = active.effective_inputs.financial
    st.caption(
        f"{basis or 'Monetary basis not established; excluded from ranking'} · "
        f"Discount base: start of {finance.base_year} · "
        f"Discount rate: {nominal_rate(active):.1%} "
        f"({('nominal' if basis else 'as entered')})."
        + (
            f" · Input price base {finance.price_base_year}"
            if basis and finance.price_base_year is not None
            else ""
        )
    )
    if pin is None:
        return
    comparator, _ = pin
    if not comparable(active, comparator):
        st.info("Delta not shown: monetary basis is not comparable to the pinned case.")
        return
    delta = active.result.lcoe_gbp_per_mwh - comparator.result.lcoe_gbp_per_mwh
    tone = "higher" if delta > 0 else "steady"
    st.html(
        f'<p class="studio-delta studio-delta--{tone}">'
        f"{delta:+,.2f} £/MWh vs pinned {escape(_label(comparator.key))}</p>"
    )
    if abs(nominal_rate(active) - nominal_rate(comparator)) > 1e-10:
        st.caption(
            "Discount rates differ. Financing assumptions affect this comparison."
        )


def _ranked_cases(
    cases: Sequence[CaseEvaluation], *, descending: bool
) -> list[ValidCase]:
    return sorted(
        (
            case
            for case in cases
            if isinstance(case, ValidCase) and price_basis(case) is not None
        ),
        key=lambda case: case.result.lcoe_gbp_per_mwh,
        reverse=descending,
    )


def _comparison(revision: Revision, active_key: CaseKey) -> None:
    technologies, scenarios = _labels()
    scenario = active_key.scenario_id
    cases = [_case_at(revision, CaseKey(tech, scenario)) for tech in technologies]
    with st.container(key="studio_compare"):
        title, order_column = st.columns([3, 1], gap="small")
        with title:
            st.subheader(f"Compare technologies · {scenarios[scenario]}")
        with order_column:
            order = st.selectbox(
                "Cost order",
                ("Lowest first", "Highest first"),
                key="studio_cost_order",
                label_visibility="collapsed",
            )
        ranked = _ranked_cases(cases, descending=order == "Highest first")
        if not ranked:
            st.info("No cases on a confirmed comparable monetary basis.")
        else:
            st.html(_comparison_bars(ranked, technologies, active_key))
        if len({round(nominal_rate(case), 10) for case in ranked}) > 1:
            st.caption("Ranked cases use different discount rates.")
        _unranked(cases, technologies)
        st.caption(
            "Generation cost only. Dispatchability and system value are not compared."
        )


def _comparison_bars(
    ranked: Sequence[ValidCase], labels: Mapping[TechnologyId, str], active: CaseKey
) -> str:
    """Render a zero-based, keyboard-readable comparison with exact values."""
    values = [case.result.lcoe_gbp_per_mwh for case in ranked]
    if not all(isfinite(value) for value in values):
        return "".join(
            f"<p>{escape(labels[case.key.technology_id])}: {value:,.2f} £/MWh</p>"
            for case, value in zip(ranked, values, strict=True)
        )
    low, high = min(0.0, *values), max(0.0, *values)
    span = high - low or 1.0
    zero = -low / span * 100
    rows = []
    for case, value in zip(ranked, values, strict=True):
        x = (value - low) / span * 100
        selected = case.key == active
        rows.append(
            f'<li class="studio-bar{" is-selected" if selected else ""}">'
            f'<span class="studio-bar-label">{escape(labels[case.key.technology_id])}'
            f"{'<small>Selected</small>' if selected else ''}</span>"
            f'<span class="studio-bar-track" aria-hidden="true" '
            f'style="--zero:{zero:.6f}%"><i '
            f'style="--from:{min(x, zero):.6f}%;--span:{abs(x - zero):.6f}%">'
            f'</i></span><span class="studio-bar-value">{value:,.2f} £/MWh</span></li>'
        )
    return (
        '<ol class="studio-bars" aria-label="Generation costs">'
        + "".join(rows)
        + "</ol>"
    )


def _unranked(
    cases: Sequence[CaseEvaluation], technologies: Mapping[TechnologyId, str]
) -> None:
    for entry in cases:
        label = technologies[entry.key.technology_id]
        if isinstance(entry, MissingCase):
            st.write(f"**{label}** · Not loaded")
        elif isinstance(entry, InvalidCase):
            st.write(f"**{label}** · Invalid")
        elif price_basis(entry) is None:
            st.write(f"**{label}** · Not ranked: monetary basis not established")


def _working() -> Revision:
    revision: Revision = st.session_state.studio_working
    return revision


def _loaded() -> Revision:
    revision: Revision = st.session_state.studio_loaded
    return revision


def _consume_edit(workspace: Workspace) -> None:
    pending: Edit | None = st.session_state.pop("studio_pending_edit", None)
    if pending is None:
        return
    previous = _working().number
    notice = st.empty()
    with notice.container():
        with st.status("Updating selected scope…", state="running", expanded=False):
            applied = workspace.apply(pending)
    notice.empty()
    if applied:
        revision = workspace.current
        st.session_state.studio_working = revision
        count = len(revision.changed_keys) if revision.number != previous else 0
        st.session_state.studio_change = (
            f"Working revision {revision.number} · {count} affected "
            f"{'case' if count == 1 else 'cases'}."
        )
    else:
        st.session_state.studio_change = "Edit not applied. Previous result retained."


def _queue_edit(source: str, target: str, scope: CaseKey | ScenarioId) -> None:
    value = float(st.session_state[source])
    # A callback precedes the full render, so neither widget is instantiated yet.
    st.session_state[target] = value
    st.session_state.studio_pending_edit = (
        LoadEdit(scope, value / 100)
        if isinstance(scope, CaseKey)
        else GasEdit(scope, value / 100)
    )


def _live_driver(
    labels: tuple[str, str],
    scope: CaseKey | ScenarioId,
    *,
    value: float,
    revision: int,
    maximum: float,
    disabled: bool,
) -> None:
    prefix = (
        f"studio_load_{scope.technology_id}__{scope.scenario_id}"
        if isinstance(scope, CaseKey)
        else f"studio_gas_{scope}"
    )
    slider, exact = f"{prefix}_slider", f"{prefix}_exact"
    version_key = f"{prefix}_version"
    if (
        st.session_state.get(version_key) != revision
        or slider not in st.session_state
        or exact not in st.session_state
    ):
        st.session_state[slider] = value
        st.session_state[exact] = value
        st.session_state[version_key] = revision
    # Close-to-default values need room to pick an exact figure, not drag.
    maximum = max(maximum, value)
    slider_col, exact_col = st.columns([3, 2], gap="small")
    with slider_col:
        st.slider(
            labels[0],
            0.0,
            maximum,
            step=0.1,
            key=slider,
            disabled=disabled,
            on_change=_queue_edit,
            args=(slider, exact, scope),
            label_visibility="collapsed",
        )
    with exact_col:
        st.number_input(
            labels[1],
            0.0,
            maximum,
            step=0.1,
            format="%.2f",
            key=exact,
            disabled=disabled,
            on_change=_queue_edit,
            args=(exact, slider, scope),
            label_visibility="collapsed",
        )


def _handle_gas(revision: Revision, key: CaseKey) -> None:
    fuelled: frozenset[TechnologyId] = st.session_state.studio_fuelled
    keys = [
        pair
        for pair in revision.cases
        if pair.scenario_id == key.scenario_id and pair.technology_id in fuelled
    ]
    names = ", ".join(_label(pair) for pair in keys)
    st.markdown("**Gas curve multiplier (%)**")
    st.caption(
        f"Shared gas curve · {len(keys)} fuelled cases"
        + (f": {names}" if names else ".")
    )
    _live_driver(
        ("Gas curve slider (%)", "Gas curve multiplier (%)"),
        key.scenario_id,
        value=revision.gas_multipliers.get(key.scenario_id, 1.0) * 100,
        revision=revision.number,
        maximum=500.0,
        disabled=not keys,
    )


def _handle_load(revision: Revision, active: CaseEvaluation) -> None:
    key = active.key
    st.markdown("**Operating load factor (%)**")
    st.caption(f"Case only · {_label(key)} · share of available hours.")
    load_default = (
        active.effective_inputs.scenario.load_factor
        if isinstance(active, ValidCase)
        else None
    )
    if load_default is not None and not isinstance(load_default, (int, float)):
        st.caption("Applying a flat factor replaces this case’s loaded annual profile.")
    _live_driver(
        ("Operating load slider (%)", "Operating load factor (%)"),
        key,
        value=float(load_default) * 100
        if isinstance(load_default, (float, int))
        else 60.0,
        revision=revision.number,
        maximum=100.0,
        disabled=not isinstance(active, ValidCase),
    )


def _clear_driver_versions() -> None:
    for name in list(st.session_state):
        if (
            isinstance(name, str)
            and name.startswith(("studio_load_", "studio_gas_"))
            and name.endswith("_version")
        ):
            del st.session_state[name]


def _edits(workspace: Workspace, revision: Revision, active: CaseEvaluation) -> None:
    with st.container(key="studio_panel"):
        st.subheader("Live edits")
        _handle_gas(revision, active.key)
        _handle_load(revision, active)
        draft = workspace.draft
        if draft is not None and draft.error:
            st.error(f"Edit not applied: {draft.error}")
        if st.button(
            "Undo last edit",
            key="studio_undo",
            disabled=revision.number == 0 and draft is None,
        ):
            undone = workspace.undo()
            st.session_state.studio_working = workspace.current
            _clear_driver_versions()
            st.session_state.studio_change = (
                "Restored the previous exact inputs."
                if undone
                else "Discarded the uncommitted input."
                if draft is not None
                else "No edit to undo."
            )
            st.rerun()


def _pin_active(active: CaseEvaluation, revision: int) -> None:
    if isinstance(active, ValidCase) and price_basis(active) is not None:
        st.session_state.studio_pin = (active, revision)


def _show_focus(workspace: Workspace) -> None:
    with st.container(key="studio_selectors"):
        key = _pick_case()
    revision = _working()
    active = _case_at(revision, key)
    with st.container(key="studio_decision"):
        result_column, edit_column = st.columns([5, 4], gap="medium")
        with result_column, st.container(key="studio_metric"):
            _render_active(active, _pin_for(), revision.number)
            st.button(
                "Pin selected case",
                key="studio_pin_selected",
                disabled=not isinstance(active, ValidCase)
                or price_basis(active) is None,
                on_click=_pin_active,
                args=(active, revision.number),
            )
        with edit_column:
            _edits(workspace, revision, active)
        _comparison(revision, key)
    baseline = _case_at(_loaded(), key)
    if isinstance(active, ValidCase) and isinstance(baseline, ValidCase):
        sources: dict[CaseKey, CaseSource] = st.session_state.studio_sources
        fuelled = st.session_state.studio_fuelled
        multiplier = (
            revision.gas_multipliers.get(key.scenario_id, 1.0)
            if key.technology_id in fuelled
            else 1.0
        )
        render_evidence(
            active,
            baseline,
            revision.number,
            multiplier=multiplier,
            source=sources.get(key),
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
    brief.render_brief_panel(
        case,
        revision_number=revision.number,
        comparator=comparator,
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


def _workspace_controls() -> None:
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


def _show_studio() -> None:
    workspace: Workspace = st.session_state.studio_workspace
    _consume_edit(workspace)
    views = [
        view
        for view, module in (("Matrix", "matrix"), ("Brief", "brief_view"))
        if find_spec(f"lconrg_app.{module}") is not None
    ]
    with st.container(key="studio_hero"):
        brand, nav = st.columns([5, 4], gap="medium")
        with brand:
            st.html(
                '<span class="studio-brand-kicker">LCONRG / DECISION WORKSPACE</span>'
            )
            st.title("LCONRG Focus")
        with nav:
            mode = st.radio(
                "Studio view",
                ["Focus", *views],
                horizontal=True,
                key="studio_view",
                label_visibility="collapsed",
            )
        st.caption(
            "Illustrative portfolio · not a market forecast."
            if st.session_state.studio_example
            else "Loaded portfolio · values reflect uploaded inputs."
        )
    if mode == "Matrix":
        _show_matrix()
    elif mode == "Brief":
        _show_brief()
    else:
        _show_focus(workspace)
    _workspace_controls()
    with st.container(key="studio_status"):
        st.html(
            '<p role="status" aria-live="polite">Last action: '
            + escape(st.session_state.studio_change)
            + "</p>"
        )


def render_focus() -> None:
    """Render Focus without changing Classic’s entry point or global styles."""
    _initialise()
    theme = (
        import_module("lconrg_app.studio_style").studio_theme()
        if find_spec("lconrg_app.studio_style") is not None
        else nullcontext()
    )
    with theme:
        _show_studio()

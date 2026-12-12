"""Native, opt-in Streamlit view for the synthetic Studio portfolio."""

from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st

from .evaluation import (
    CaseEvaluation,
    InvalidCase,
    MissingCase,
    ValidCase,
    evaluate_case,
)
from .focus_examples import (
    REFERENCE,
    SAMPLE_REVISION,
    SCENARIOS,
    STARTING_PAIR,
    TECHNOLOGIES,
    example_portfolio,
)
from .portfolio import CaseKey, ScenarioId


@dataclass(frozen=True)
class PinnedComparison:
    """Keep only the fixed, immutable values needed for an alpha comparator."""

    key: CaseKey
    lcoe: float
    price_basis: str | None
    revision: str
    wacc: float


def _label(key: CaseKey) -> str:
    return f"{TECHNOLOGIES[key.technology_id]} / {SCENARIOS[key.scenario_id]}"


def _basis(case: ValidCase) -> str | None:
    # The engine labels the ledger nominal when inflation handling is enabled.
    # Without it, raw input currency terms need explicit attestations to compare.
    finance = case.effective_inputs.financial
    if finance.inflation_rate is not None:
        return "Flat nominal GBP per net MWh"
    return None


def _nominal_rate(case: ValidCase) -> float:
    finance = case.effective_inputs.financial
    if finance.discount_rate_basis == "real" and finance.inflation_rate is not None:
        return (1 + finance.discount_rate) * (1 + finance.inflation_rate) - 1
    return finance.discount_rate


def _snapshot(case: ValidCase) -> PinnedComparison:
    return PinnedComparison(
        case.key,
        case.result.lcoe_gbp_per_mwh,
        _basis(case),
        SAMPLE_REVISION,
        _nominal_rate(case),
    )


def _render_active(active: CaseEvaluation, pin: PinnedComparison | None) -> None:
    st.subheader(_label(active.key))
    st.caption(SAMPLE_REVISION)
    if isinstance(active, MissingCase):
        st.info("Not loaded: no case was supplied for this technology and scenario.")
        return
    if isinstance(active, InvalidCase):
        st.error(f"Invalid: {active.error}")
        return

    basis = _basis(active)
    st.metric(
        "Levelised cost of electricity", f"£{active.result.lcoe_gbp_per_mwh:,.2f}/MWh"
    )
    finance = active.effective_inputs.financial
    st.caption(
        f"{basis or 'Monetary basis not established; excluded from ranking'} · "
        f"Discount base: start of {finance.base_year} · "
        f"Discount rate: {_nominal_rate(active):.1%} "
        f"({('nominal' if basis else 'as entered')})."
    )
    if basis and finance.price_base_year is not None:
        st.caption(f"Input price base year: {finance.price_base_year}.")
    if pin is None:
        return
    if basis is None or basis != pin.price_basis:
        st.info("Delta not shown: monetary basis is not comparable to the pinned case.")
        return
    change = active.result.lcoe_gbp_per_mwh - pin.lcoe
    st.write(f"**{change:+,.2f} £/MWh** vs pinned {_label(pin.key)}")
    if abs(_nominal_rate(active) - pin.wacc) > 1e-10:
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
            if isinstance(case, ValidCase) and _basis(case) is not None
        ),
        key=lambda case: case.result.lcoe_gbp_per_mwh,
        reverse=descending,
    )


def _render_comparison(
    scenario: ScenarioId, cases: Sequence[CaseEvaluation], active_key: CaseKey
) -> None:
    st.subheader(f"Compare technologies · {SCENARIOS[scenario]}")
    st.caption(
        "Generation cost only. Differences in dispatchability and system value "
        "are not compared."
    )
    order = st.selectbox(
        "Cost order", ("Lowest first", "Highest first"), key="studio_cost_order"
    )
    ranked = _ranked_cases(cases, descending=order == "Highest first")
    if not ranked:
        st.info("No cases on a confirmed comparable monetary basis.")
    for rank, case in enumerate(ranked, 1):
        label = TECHNOLOGIES[case.key.technology_id]
        selected = " · Selected" if case.key == active_key else ""
        st.write(
            f"{rank}. **{label}** · £{case.result.lcoe_gbp_per_mwh:,.2f}/MWh{selected}"
        )
    if len({round(_nominal_rate(case), 10) for case in ranked}) > 1:
        st.caption("Ranked cases use different discount rates.")
    for entry in cases:
        label = TECHNOLOGIES[entry.key.technology_id]
        if isinstance(entry, MissingCase):
            st.write(f"**{label}** · Not loaded")
        elif isinstance(entry, InvalidCase):
            st.write(f"**{label}** · Invalid")
        elif _basis(entry) is None:
            st.write(f"**{label}** · Not ranked: monetary basis not established")


def render_focus() -> None:
    """Render a one-column Focus preview with stable IDs and an explicit pin."""
    st.title("LCONRG Focus")
    st.caption("Focus / Preview · Illustrative inputs; not a market forecast.")
    technology = st.selectbox(
        "Technology",
        list(TECHNOLOGIES),
        format_func=TECHNOLOGIES.__getitem__,
        key="studio_technology",
    )
    scenario = st.selectbox(
        "Studio scenario",
        list(SCENARIOS),
        format_func=SCENARIOS.__getitem__,
        key="studio_scenario",
    )
    if technology is None or scenario is None:
        st.info("Select a technology and scenario.")
        return
    active_key = CaseKey(technology, scenario)
    portfolio = example_portfolio()
    cases = {
        key: evaluate_case(portfolio, key)
        for key in (CaseKey(candidate, scenario) for candidate in TECHNOLOGIES)
    }
    active = cases[active_key]
    if "studio_pin" not in st.session_state:
        base = cases.get(STARTING_PAIR) if scenario == REFERENCE else None
        if base is None:
            base = evaluate_case(portfolio, STARTING_PAIR)
        if isinstance(base, ValidCase):
            st.session_state.studio_pin = _snapshot(base)
    can_pin = isinstance(active, ValidCase) and _basis(active) is not None
    requested = st.button(
        "Pin selected case", key="studio_pin_selected", disabled=not can_pin
    )
    if requested and can_pin and isinstance(active, ValidCase):
        st.session_state.studio_pin = _snapshot(active)
    pin: PinnedComparison | None = st.session_state.get("studio_pin")
    if pin is not None:
        st.caption(
            f"Pinned comparator: {_label(pin.key)} · "
            f"£{pin.lcoe:,.2f}/MWh · {pin.revision}"
        )
    _render_active(active, pin)
    _render_comparison(scenario, list(cases.values()), active_key)

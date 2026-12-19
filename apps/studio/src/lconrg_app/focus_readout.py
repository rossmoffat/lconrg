"""Native Streamlit readout and evidence for the three Focus costs."""

from collections.abc import Callable
from typing import TypedDict

import streamlit as st

from lconrg import COST_LABELS, ComparisonMeasure

from .evaluation import ValidCase
from .focus_attribution import display_delta, pricing_comparable
from .focus_metrics import focus_metrics
from .portfolio import CaseKey
from .studio_finance import comparable


class CostQuote(TypedDict):
    """One cost card and its expanded evidence."""

    label: str
    value: float | None
    delta: float | None
    unit: str
    context: str
    fold: str
    basis: str
    parts: list[tuple[str, float]]
    note: str


def _inapplicable_costs(active: ValidCase, known_unfuelled: bool) -> set[str]:
    plant = active.effective_inputs.plant
    result = set()
    # Absence from the shared gas-edit scope does not establish that an imported
    # plant is unfuelled (for example, it could burn hydrogen or use a flat price).
    if known_unfuelled:
        result.add("fuel_gbp")
    if plant.fuel_carbon_intensity_t_per_mwh == 0 or plant.carbon_capture_rate == 1:
        result.add("carbon_emissions_gbp")
    if plant.fuel_carbon_intensity_t_per_mwh == 0 or plant.carbon_capture_rate == 0:
        result.add("carbon_transport_storage_gbp")
    return result


def cost_payload(
    active: ValidCase,
    pricing: ValidCase,
    peer: ValidCase | None,
    label: Callable[[CaseKey], str],
    year: int | None,
    *,
    known_unfuelled: bool = False,
) -> list[CostQuote]:
    """Prepare the three readouts from a single Python ledger."""
    omitted = _inapplicable_costs(active, known_unfuelled)
    omitted_labels = {COST_LABELS[cost] for cost in omitted}
    current, baseline = focus_metrics(active, year), focus_metrics(pricing, year)
    basis_ok = pricing_comparable(pricing, active)
    srmc_ok = pricing_comparable(pricing, active, ComparisonMeasure.SRMC, year)
    fixed_ok = pricing_comparable(pricing, active, ComparisonMeasure.FIXED_COST)
    peer_note = ""
    if peer is not None:
        if comparable(active, peer):
            movement = current.lcoe - peer.result.lcoe_gbp_per_mwh
            peer_note = (
                f"{movement:+,.2f} £/MWh vs comparison benchmark {label(peer.key)}."
            )
        else:
            peer_note = (
                "Comparison benchmark delta withheld: financial conventions differ "
                "or are unconfirmed."
            )
    return [
        _quote(
            "Whole-life cost · LCOE",
            current.lcoe,
            baseline.lcoe if basis_ok else None,
            "£/MWh",
            "Lifetime · per net MWh",
            "LCOE breakdown",
            "Whole-life components · £/MWh net",
            {
                COST_LABELS.get(str(name), str(name)): value
                for name, value in active.result.cost_breakdown_gbp_per_mwh.items()
                if name not in omitted or value != 0
            },
            peer_note,
        ),
        _quote(
            "Dispatch cost · SRMC",
            current.srmc,
            baseline.srmc if srmc_ok else None,
            "£/MWh",
            "",
            "SRMC breakdown",
            "Variable costs · £/MWh net",
            {
                name: value
                for name, value in current.srmc_parts.items()
                if name not in omitted_labels or value != 0
            },
            (
                "No modeled generation for this delivery selection."
                if current.srmc is None
                else "The average is weighted by discounted net generation. "
                "Uses constant efficiency and excludes start-up and no-load costs."
            ),
        ),
        _quote(
            "Annualised fixed cost",
            current.fixed,
            baseline.fixed if fixed_ok else None,
            "£/kW/year",
            "Per installed kW",
            "Annualised fixed cost breakdown",
            "Annualised components · £/kW/year",
            current.fixed_parts,
            "Discounted CAPEX and fixed O&M per discounted installed kW-year. "
            "Not a firm capacity cost.",
        ),
    ]


def _quote(
    label: str,
    value: float | None,
    baseline: float | None,
    unit: str,
    context: str,
    fold: str,
    basis: str,
    parts: dict[str, float],
    note: str,
) -> CostQuote:
    delta = (
        display_delta(value, baseline)
        if value is not None and baseline is not None
        else None
    )
    return CostQuote(
        label=label,
        value=value,
        delta=delta,
        unit=unit,
        context=context,
        fold=fold,
        basis=basis,
        parts=list(parts.items()),
        note=note,
    )


def render_calculation(active: ValidCase, pricing: ValidCase) -> None:
    """Reconcile the headline and explain numerator/denominator movement."""
    with st.expander("View calculation · present-value inputs for LCOE"):
        current, baseline = focus_metrics(active), focus_metrics(pricing)
        st.write(
            f"**£{current.pv_cost:,.2f}** discounted lifetime cost ÷ "
            f"**{current.pv_net_mwh:,.2f} MWh** discounted net generation = "
            f"**£{current.lcoe:,.2f}/MWh**."
        )
        if not pricing_comparable(pricing, active):
            return
        st.caption(
            f"Pricing baseline → working: £{baseline.pv_cost / 1e9:,.3f}bn → "
            f"£{current.pv_cost / 1e9:,.3f}bn; {baseline.pv_net_mwh / 1e6:,.3f} → "
            f"{current.pv_net_mwh / 1e6:,.3f} TWh."
        )
        if (
            current.lcoe > baseline.lcoe
            and current.pv_cost < baseline.pv_cost
            and current.pv_net_mwh < baseline.pv_net_mwh
        ):
            st.info(
                "Less generation outweighed lower total cost, raising cost per MWh."
            )

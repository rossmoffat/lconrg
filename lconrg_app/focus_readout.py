"""Native Streamlit readout and evidence for the three Focus costs."""

from collections.abc import Callable

import streamlit as st

from lconrg.scenario import COST_LABELS

from .evaluation import ValidCase
from .focus_metrics import focus_metrics, operating_years
from .portfolio import CaseKey
from .studio_finance import comparable
from .studio_style import breakdown, quote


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


def render_readout(
    active: ValidCase,
    pricing: ValidCase,
    peer: ValidCase | None,
    label: Callable[[CaseKey], str],
    *,
    known_unfuelled: bool = False,
) -> None:
    """Provide the LCOE-first native readout and consistent cost breakdowns."""
    omitted = _inapplicable_costs(active, known_unfuelled)
    omitted_labels = {COST_LABELS[cost] for cost in omitted}
    years = operating_years(active)
    selected = st.session_state.get("studio_delivery_selection")
    if (
        st.session_state.pop("studio_sync_delivery", False)
        or "studio_delivery_period" not in st.session_state
        or (selected is not None and selected not in years)
    ):
        st.session_state.studio_delivery_period = (
            selected if selected in years else "average"
        )
    with st.container(key="studio_readout"):
        main, dispatch, fixed = st.columns([1.16, 1, 1], gap=None)
        dispatch_metric = dispatch.container()
        with dispatch:
            period = st.selectbox(
                "Delivery period",
                ["average", *years],
                format_func=lambda value: (
                    f"{years[0]}–{years[:6][-1] % 100:02d} avg."
                    if value == "average" and len(years) > 1
                    else (str(years[0]) if value == "average" else str(value))
                ),
                key="studio_delivery_period",
                help="Average for the first six operating years, weighted by "
                "discounted net generation. Or choose a single year.",
            )
        year = period if isinstance(period, int) else None
        st.session_state.studio_delivery_selection = year
        current, anchor = focus_metrics(active, year), focus_metrics(pricing, year)
        basis_ok = comparable(active, pricing)
        with main:
            components = active.result.cost_breakdown_gbp_per_mwh
            quote(
                "Whole-life cost · LCOE",
                current.lcoe,
                "MWh",
                anchor.lcoe if basis_ok else None,
            )
            st.html('<p class="studio-quote-context">Lifetime · per net MWh</p>')
            with st.expander("LCOE breakdown"):
                breakdown(
                    {
                        COST_LABELS.get(str(name), str(name)): value
                        for name, value in components.items()
                        if name not in omitted or value != 0
                    },
                    "Whole-life components · £/MWh net",
                    stacked=True,
                )
                if peer is not None and comparable(active, peer):
                    movement = current.lcoe - peer.result.lcoe_gbp_per_mwh
                    st.write(
                        f"{movement:+,.2f} £/MWh vs pinned peer {label(peer.key)}."
                    )
                elif peer is not None:
                    st.caption(
                        "Pinned peer delta withheld: financial conventions differ "
                        "or are unconfirmed."
                    )
        with dispatch_metric:
            quote(
                "Dispatch cost · SRMC",
                current.srmc,
                "MWh",
                anchor.srmc if basis_ok else None,
            )
        with dispatch:
            with st.expander("SRMC breakdown"):
                if current.srmc is None:
                    st.info("No modeled generation for this delivery selection.")
                else:
                    breakdown(
                        {
                            name: value
                            for name, value in current.srmc_parts.items()
                            if name not in omitted_labels or value != 0
                        },
                        "Variable costs · £/MWh net",
                    )
                st.caption(
                    "The average is weighted by discounted net generation. "
                    "Uses constant efficiency and excludes start-up and no-load costs."
                )
        with fixed:
            quote(
                "Annualised fixed cost",
                current.fixed,
                "kW/year",
                anchor.fixed if basis_ok else None,
            )
            st.html('<p class="studio-quote-context">Per installed kW</p>')
            with st.expander("Annualised fixed cost breakdown"):
                breakdown(current.fixed_parts, "Annualised components · £/kW/year")
                st.caption(
                    "Discounted CAPEX and fixed O&M per discounted installed kW-year. "
                    "Not a firm capacity cost."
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

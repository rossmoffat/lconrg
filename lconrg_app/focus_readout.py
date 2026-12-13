"""Native Streamlit readout and evidence for the three Focus costs."""

from collections.abc import Callable

import pandas as pd
import streamlit as st

from lconrg.scenario import COST_LABELS

from .evaluation import ValidCase
from .focus_metrics import focus_metrics, operating_years
from .portfolio import CaseKey
from .studio_finance import comparable


def _currency(value: float | None, unit: str) -> str:
    return "Not available" if value is None else f"£{value:,.2f}/{unit}"


def _delta(value: float | None, base: float | None, unit: str) -> None:
    if value is None or base is None:
        st.caption("No comparable pricing-baseline movement.")
    else:
        difference = value - base
        direction = (
            "No movement" if abs(difference) < 0.005 else f"{difference:+,.2f} £/{unit}"
        )
        st.caption(f"{direction} vs pricing baseline")


def _breakdown(parts: dict[str, float], unit: str) -> None:
    st.dataframe(
        pd.DataFrame(
            [(name, value) for name, value in parts.items()],
            columns=["Component", unit],
        ),
        column_config={unit: st.column_config.NumberColumn(format="%.4f")},
        hide_index=True,
        width="stretch",
    )


def render_readout(
    active: ValidCase,
    pricing: ValidCase,
    peer: ValidCase | None,
    label: Callable[[CaseKey], str],
) -> None:
    """Provide the LCOE-first native readout and consistent cost breakdowns."""
    years = operating_years(active)
    selected = st.session_state.get("studio_delivery_selection")
    if (
        st.session_state.pop("studio_sync_delivery", False)
        or "studio_delivery_period" not in st.session_state
    ):
        st.session_state.studio_delivery_period = (
            selected if selected in years else None
        )
    if selected is not None and selected not in years:
        st.session_state.studio_delivery_period = None
    main, dispatch, fixed = st.columns([1.4, 1, 1], gap="medium")
    dispatch_metric = dispatch.container()
    with dispatch:
        year = st.selectbox(
            "Delivery period",
            [None, *years],
            format_func=lambda value: (
                f"{years[0]}–{years[:6][-1]} weighted average"
                if value is None
                else str(value)
            ),
            key="studio_delivery_period",
        )
    st.session_state.studio_delivery_selection = year
    current, anchor = focus_metrics(active, year), focus_metrics(pricing, year)
    basis_ok = comparable(active, pricing)
    with main:
        st.metric("Whole-life cost · LCOE", _currency(current.lcoe, "MWh"))
        _delta(current.lcoe, anchor.lcoe if basis_ok else None, "MWh")
        st.caption("Per net MWh over the asset life.")
        with st.expander("LCOE breakdown"):
            _breakdown(
                {
                    COST_LABELS.get(str(name), str(name)): value
                    for name, value in active.result.cost_breakdown_gbp_per_mwh.items()
                },
                "£/MWh net",
            )
            if peer is not None and comparable(active, peer):
                movement = current.lcoe - peer.result.lcoe_gbp_per_mwh
                st.write(f"{movement:+,.2f} £/MWh vs pinned peer {label(peer.key)}.")
            elif peer is not None:
                st.caption(
                    "Pinned peer delta withheld: financial conventions differ "
                    "or are unconfirmed."
                )
    with dispatch_metric:
        st.metric("Dispatch cost · SRMC", _currency(current.srmc, "MWh"))
        _delta(current.srmc, anchor.srmc if basis_ok else None, "MWh")
    with dispatch:
        with st.expander("SRMC breakdown"):
            if current.srmc is None:
                st.info("No modeled generation for this delivery selection.")
            else:
                _breakdown(current.srmc_parts, "£/MWh net")
            st.caption(
                "Fuel, carbon, storage and variable O&M. Average uses discounted net "
                "generation weights. A single year uses that year’s net generation. "
                "Constant efficiency. Excludes start-up and no-load costs."
            )
    with fixed:
        st.metric("Annualised fixed cost", _currency(current.fixed, "kW/year"))
        _delta(current.fixed, anchor.fixed if basis_ok else None, "kW/year")
        with st.expander("Annualised fixed cost breakdown"):
            _breakdown(current.fixed_parts, "£/kW/year")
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

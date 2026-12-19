"""Explain the same revision that supplies Focus’s headline cost."""

from collections.abc import Mapping
from inspect import signature
from io import StringIO

import altair as alt
import pandas as pd
import streamlit as st

from lconrg import COST_LABELS, calendar_year

from .evaluation import ValidCase
from .focus_import import CaseSource
from .studio_finance import price_basis, result_discount_label, valuation_label


def _plot_data(case: ValidCase, baseline: ValidCase) -> pd.DataFrame:
    current = case.effective_inputs
    previous = baseline.effective_inputs
    start = current.plant.start_year
    years = range(start, start + current.plant.lifetime_years)
    result = []
    groups = [
        ("Loaded", previous.scenario.fuel_price_gbp_per_mwh),
        ("Working", current.scenario.fuel_price_gbp_per_mwh),
    ]
    for label, profile in groups:
        values: dict[int, float] = {}
        if isinstance(profile, (Mapping, pd.Series)):
            values = {
                calendar_year(key): float(amount) for key, amount in profile.items()
            }
        for year in years:
            value = (
                values.get(year)
                if isinstance(profile, (Mapping, pd.Series))
                else float(profile)
            )
            result.append({"Year": year, "Input gas price": value, "Curve": label})
    return pd.DataFrame(result)


def _render_gas(data: pd.DataFrame) -> None:
    st.subheader("Gas price curve")
    st.caption("GBP/MWh of fuel (HHV), in each input’s stated monetary basis.")
    series = data.pivot(index="Year", columns="Curve", values="Input gas price")
    if all(series[name].nunique() <= 1 for name in series):
        year = series.index[0]
        st.write(
            f"Flat input · Loaded £{series.loc[year, 'Loaded']:,.2f} · "
            f"Working £{series.loc[year, 'Working']:,.2f} per MWh HHV."
        )
    else:
        prices = data["Input gas price"].dropna()
        low = min(0.0, float(prices.min()) * 1.30)
        high = max(0.0, float(prices.max()) * 1.30)
        if low == high:
            high = 1.0
        ticks = sorted({low, low / 2, 0, high / 2, high})
        chart = (
            alt.Chart(data)
            .mark_line()
            .encode(
                x=alt.X("Year:O", axis=alt.Axis(labelAngle=0, labelOverlap=True)),
                y=alt.Y(
                    "Input gas price:Q",
                    title="Input gas price (£/MWh HHV)",
                    scale=alt.Scale(domain=[low, high], nice=False),
                    axis=alt.Axis(values=ticks, format=".3~s", labelPadding=6),
                ),
                color=alt.Color(
                    "Curve:N",
                    scale=alt.Scale(
                        domain=["Loaded", "Working"],
                        range=["#667a72", "#13654f"],
                    ),
                ),
                strokeDash=alt.StrokeDash(
                    "Curve:N",
                    scale=alt.Scale(
                        domain=["Loaded", "Working"],
                        range=[[6, 4], [1, 0]],
                    ),
                    legend=None,
                ),
                tooltip=["Year:O", "Curve:N", "Input gas price:Q"],
            )
            # Use the explicit object supported by the Vega renderer bundled
            # with both the Streamlit floor and the locked release.
            .properties(
                background="transparent",
                padding={"top": 8, "right": 8, "bottom": 8, "left": 8},
            )
            .configure_axis(
                titleColor="#142a21",
                labelColor="#3d5147",
                gridColor="#d2dbd4",
                domainColor="#91a097",
                tickColor="#91a097",
            )
        )
        if "width" in signature(st.altair_chart).parameters:
            st.altair_chart(chart, width="stretch", theme=None)
        else:
            st.altair_chart(chart, use_container_width=True, theme=None)
    with st.expander("Gas price data table"):
        st.dataframe(series, width="stretch")


def _load_text(case: ValidCase) -> str:
    load = case.effective_inputs.scenario.load_factor
    if isinstance(load, (Mapping, pd.Series)):
        return "Annual profile"
    return f"{load:.1%} of available hours"


def _render_key_inputs(
    case: ValidCase, baseline: ValidCase, source: CaseSource | None
) -> None:
    inputs = case.effective_inputs
    plant, finance = inputs.plant, inputs.financial
    fuel_source = (
        f"Market CSV {source.market_name}"
        if source is not None and source.gas_from_market
        else f"Case JSON {source.case_name}"
        if source
        else "Loaded source case"
    )
    lines = {
        "Capacity": f"{plant.capacity_mw:,.0f} MW net",
        "Operating life": f"{plant.lifetime_years} years from {plant.start_year}",
        "HHV efficiency": f"{plant.efficiency:.1%}",
        "Load factor": _load_text(case),
        "Loaded load factor": _load_text(baseline),
        "Fuel carbon intensity": (
            f"{plant.fuel_carbon_intensity_t_per_mwh:g} tCO₂/MWh HHV"
        ),
        "Discount rate": result_discount_label(case),
        "Valuation date": valuation_label(finance),
        "Default financial input base": str(finance.price_base_year or "Not supplied"),
        "Output convention": price_basis(case) or "Monetary basis not established",
        "Gas input source": fuel_source,
    }
    if source and source.market_name:
        lines["Explicit market binding"] = source.market_name
    if source:
        lines["Loaded inputs"] = source.case_name
    scalar = {
        "Availability": (plant.availability, "%"),
        "Carbon price": (inputs.scenario.carbon_price_gbp_per_tonne, "GBP/tCO₂"),
        "Fixed O&M": (plant.fixed_opex_gbp, "GBP/year"),
        "Variable O&M": (plant.variable_opex_gbp_per_mwh, "GBP/MWh net"),
    }
    for name, (value, unit) in scalar.items():
        if isinstance(value, (Mapping, pd.Series)):
            lines[name] = f"Annual profile · {unit}"
        elif value is not None:
            lines[name] = f"{value:.1%}" if unit == "%" else f"{value:,.2f} {unit}"
    st.dataframe(
        pd.DataFrame(list(lines.items()), columns=["Input", "Effective value"]),
        hide_index=True,
        width="stretch",
    )


def _render_ledger(case: ValidCase, loaded: ValidCase, revision: int) -> None:
    result = case.result
    ledger = result.annual_cashflows
    discounted_cost = ledger.discounted_cost_gbp.sum()
    discounted_output = ledger.discounted_generation_mwh.sum()
    st.subheader("Reconcile the result")
    st.write(
        f"Discounted cost **£{discounted_cost / 1e6:,.2f}m** ÷ discounted net "
        f"generation **{discounted_output:,.0f} MWh** "
        f"= **£{result.lcoe_gbp_per_mwh:,.2f}/MWh**."
    )
    original = loaded.result.annual_cashflows
    original_cost = original.discounted_cost_gbp.sum()
    original_output = original.discounted_generation_mwh.sum()
    st.caption(
        f"Loaded → working · PV cost £{original_cost / 1e9:,.2f}bn → "
        f"£{discounted_cost / 1e9:,.2f}bn · discounted net generation "
        f"{original_output / 1e6:,.2f} → {discounted_output / 1e6:,.2f} TWh."
    )
    if (
        result.lcoe_gbp_per_mwh > loaded.result.lcoe_gbp_per_mwh
        and discounted_cost < original_cost
        and discounted_output < original_output
    ):
        st.info("Less generation outweighed lower total cost, raising cost per MWh.")
    parts = result.cost_breakdown_gbp_per_mwh.rename(index=COST_LABELS)
    st.dataframe(parts.rename("Signed £/MWh").to_frame(), width="stretch")
    if st.checkbox("Show annual cash flows", key="studio_show_ledger"):
        detailed = ledger.join(result.annual_lcoe_gbp_per_mwh)
        st.dataframe(detailed, width="stretch")
        st.caption("Annual LCOE is blank where no electricity is generated.")
        csv = StringIO()
        detailed.to_csv(csv)
        st.download_button(
            f"Download revision R{revision:02d} cash flows CSV",
            csv.getvalue(),
            f"studio-r{revision}-cashflows.csv",
            mime="text/csv",
            on_click="ignore",
            key="studio_ledger_download",
        )


def render_evidence(
    case: ValidCase,
    baseline: ValidCase,
    revision: int,
    *,
    source: CaseSource | None,
) -> None:
    """Show effective assumptions, scoped provenance and reconcilable net output."""
    with st.container(key="studio_evidence"):
        if not st.checkbox("Show assumptions and evidence", key="studio_show_evidence"):
            return
        st.caption(f"Evidence from working revision R{revision:02d}")
        _render_key_inputs(case, baseline, source)
        _render_gas(_plot_data(case, baseline))
        _render_ledger(case, baseline, revision)

"""Render the effective inputs and conventions behind Studio's cost metrics."""

from collections.abc import Mapping
from math import isclose
from typing import Literal

import pandas as pd
import streamlit as st

from lconrg import Case, Profile, YearMapping

from .evaluation import CaseEvaluation, ValidCase
from .focus_import import CaseSource
from .focus_sources import SOURCE_TAGS
from .revisions import driver_values
from .studio_finance import (
    inflation_label,
    price_basis,
    result_discount_label,
    valuation_label,
)


def _series(value: Profile | None) -> list[float]:
    if isinstance(value, pd.Series):
        return [float(v) for v in value.tolist()]
    if isinstance(value, Mapping):
        return [float(v) for v in value.values()]
    return [] if value is None else [float(value)]


def _display(value: Profile | None, format_spec: str, prefix: str = "") -> str:
    values = _series(value)
    if not values:
        return "Not set"
    lo, hi = min(values), max(values)
    start = f"{prefix}{lo:{format_spec}}"
    return start if isclose(lo, hi) else f"{start} to {prefix}{hi:{format_spec}}"


def _schedule(value: YearMapping) -> str:
    if not value:
        return "Not set"
    return f"£{sum(value.values()):,.0f} over {len(value)} scheduled years"


def _plant_rows(case: Case) -> dict[str, str]:
    p = case.plant
    return {
        "Net installed capacity": f"{p.capacity_mw:,.1f} MW",
        "Fuel efficiency (HHV, where fuelled)": f"{p.efficiency:.1%}",
        "Technical availability": _display(p.availability, ".1%"),
        "Operating life": (
            f"{p.lifetime_years} years · {p.start_year}–"
            f"{p.start_year + p.lifetime_years - 1}"
        ),
        "CAPEX · input schedule total": _schedule(p.capital_cost_gbp),
        "Fixed O&M": _display(p.fixed_opex_gbp, ",.0f", "£") + "/year",
        "Variable O&M": (
            _display(p.variable_opex_gbp_per_mwh, ",.2f", "£") + "/MWh net"
            if p.variable_opex_gbp_per_mwh is not None
            else _display(p.variable_opex_gbp_per_hour, ",.2f", "£") + "/operating hour"
        ),
        "Major maintenance": _schedule(p.major_maintenance_gbp),
        "Decommissioning": _schedule(p.decommissioning_gbp),
        "Residual value": _schedule(p.residual_value_gbp),
        "Fuel emissions intensity": (
            f"{p.fuel_carbon_intensity_t_per_mwh:.4f} tCO₂/MWh HHV"
        ),
        "Carbon capture": f"{p.carbon_capture_rate:.1%}",
    }


def _market_rows(case: Case) -> dict[str, str]:
    s = case.scenario
    return {
        "Load factor (share of available hours)": _display(s.load_factor, ".1%"),
        "Hours used per calendar year": _display(s.hours_in_year, ",.0f"),
        "Gas price": _display(s.fuel_price_gbp_per_mwh, ",.2f", "£") + "/MWh HHV",
        "Carbon price": _display(s.carbon_price_gbp_per_tonne, ",.2f", "£") + "/tCO₂",
        "CO₂ transport and storage": (
            _display(s.co2_transport_storage_gbp_per_tonne, ",.2f", "£") + "/t captured"
        ),
    }


def _financial_rows(case: ValidCase) -> dict[str, str]:
    inputs = case.effective_inputs
    f = inputs.financial
    metadata = case.result.pricing_metadata
    rows = {
        "Discount rate": result_discount_label(case),
        "Valuation date": valuation_label(f),
        "Default financial input basis": f.price_basis.title(),
        "Default financial input base year": str(f.price_base_year or "Not specified"),
        "Inflation conversion": inflation_label(f),
        "Cost-specific input basis": (
            ", ".join(
                f"{key}: {basis}" for key, basis in f.price_basis_overrides.items()
            )
            or "No overrides"
        ),
        "Output monetary basis": price_basis(case) or "Not established",
    }
    if metadata is not None and metadata.valuation_date is not None:
        rows["Financial year end"] = str(metadata.year_end)
        rows["Reporting price month"] = str(metadata.reporting_price_date)
        dates = metadata.input_price_base_dates or {}
        rows["Effective input price basis by cost"] = ", ".join(
            f"{name}: {basis} {dates.get(name) or ''}".strip()
            for name, basis in metadata.input_price_bases.items()
        )
    return rows


def _rows(
    current: dict[str, str],
    opening: dict[str, str],
    source_tag: str,
    edited: set[str] | None = None,
) -> pd.DataFrame:
    return pd.DataFrame(
        (
            (
                name,
                value,
                "Edited"
                if opening.get(name) != value or name in (edited or ())
                else source_tag,
            )
            for name, value in current.items()
        ),
        columns=["Model input", "Effective value", "Provenance"],
    )


def render_model_inputs(
    active: ValidCase,
    opening: CaseEvaluation,
    source_kind: str,
    source: CaseSource | None,
) -> None:
    """Show current assumptions alongside a plain-language provenance marker."""
    base = opening if isinstance(opening, ValidCase) else active
    tag = SOURCE_TAGS.get(source_kind, "Loaded")
    with st.expander("Model Inputs & Calculation Basis"):
        st.caption(
            f"{tag} inputs. Edited rows differ from the opening case. Ranges indicate "
            "annual profiles; full annual values are in Evidence."
        )
        if source is not None:
            st.text(
                f"Case: {source.case_name}"
                + (f" · Market CSV: {source.market_name}" if source.market_name else "")
            )
        active_case, opening_case = active.effective_inputs, base.effective_inputs
        drivers: tuple[tuple[Literal["gas", "carbon", "load"], str], ...] = (
            ("gas", "Gas price"),
            ("carbon", "Carbon price"),
            ("load", "Load factor (share of available hours)"),
        )
        edited = {
            label
            for driver, label in drivers
            if driver_values(active_case, driver) != driver_values(opening_case, driver)
        }
        for title, current, loaded in (
            (
                "Plant and cost assumptions",
                _plant_rows(active_case),
                _plant_rows(opening_case),
            ),
            (
                "Operations and markets",
                _market_rows(active_case),
                _market_rows(opening_case),
            ),
            ("Financial basis", _financial_rows(active), _financial_rows(base)),
        ):
            st.subheader(title)
            st.table(_rows(current, loaded, tag, edited), border="horizontal")
        st.caption(
            "LCOE = discounted lifetime costs ÷ discounted net generation. "
            "Annualised fixed cost = (discounted capital + discounted fixed O&M) ÷ "
            "discounted installed capacity-years. SRMC uses "
            "fuel, carbon, variable O&M and CO₂ transport and storage per net MWh."
        )

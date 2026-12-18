"""Derive the three Focus measures from one native engine ledger."""

from dataclasses import dataclass

import pandas as pd

from .evaluation import ValidCase

_DISPATCH_PARTS = {
    "Fuel": "fuel_gbp",
    "Carbon emissions": "carbon_emissions_gbp",
    "CO₂ transport and storage": "carbon_transport_storage_gbp",
    "Variable O&M": "variable_opex_gbp",
}


@dataclass(frozen=True)
class FocusMetrics:
    """Costs and quantities reconciled to the same evaluated result."""

    lcoe: float
    fixed: float
    fixed_parts: dict[str, float]
    srmc: float | None
    srmc_parts: dict[str, float]
    pv_cost: float
    pv_net_mwh: float


def operating_years(cell: ValidCase) -> range:
    """Return the case's operating years, excluding construction and retirement."""
    plant = cell.effective_inputs.plant
    return range(plant.start_year, plant.start_year + plant.lifetime_years)


def _dispatch_cost(
    ledger: pd.DataFrame,
    years: range,
    year: int | None,
) -> dict[str, float]:
    window = years[:6] if year is None else range(year, year + 1)
    rows = (
        ledger.loc[ledger.index.intersection(list(window))]
        if year in years or year is None
        else ledger.iloc[0:0]
    )
    weight = rows["discount_factor"] if year is None else 1.0
    net_mwh = float((rows["generation_mwh"] * weight).sum())
    if net_mwh <= 0:
        return {}
    return {
        label: float((rows[column] * weight).sum() / net_mwh)
        for label, column in _DISPATCH_PARTS.items()
    }


def focus_metrics(cell: ValidCase, year: int | None = None) -> FocusMetrics:
    """Use selected delivery year or PV-net-generation-weighted first six years."""
    result = cell.result
    ledger = result.annual_cashflows
    discount = ledger["discount_factor"]
    capacity_years = float(
        (ledger["capacity_mw"] * discount * ledger.get("period_fraction", 1.0)).sum()
        * 1000
    )
    fixed = {
        label: float((ledger[column] * discount).sum() / capacity_years)
        for label, column in (
            ("Annualised CAPEX", "capital_gbp"),
            ("Fixed O&M", "fixed_opex_gbp"),
        )
    }
    dispatch = _dispatch_cost(ledger, operating_years(cell), year)
    return FocusMetrics(
        lcoe=result.lcoe_gbp_per_mwh,
        fixed=result.annualised_fixed_cost_gbp_per_kw_year,
        fixed_parts=fixed,
        srmc=sum(dispatch.values()) if dispatch else None,
        srmc_parts=dispatch,
        pv_cost=float(ledger["discounted_cost_gbp"].sum()),
        pv_net_mwh=float(ledger["discounted_generation_mwh"].sum()),
    )

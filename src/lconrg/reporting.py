"""Interpret evaluated financial results without re-running the engine."""

from dataclasses import dataclass

import pandas as pd

from ._pricing import _effective_rate, _price_basis_overrides
from .case import Case
from .scenario import (
    MAX_YEAR,
    MIN_YEAR,
    MONETARY_INPUTS,
    FinancialAssumptions,
    LCOEResult,
)


@dataclass(frozen=True)
class AnnualisedFixedCostBreakdown:
    """Discounted capital and fixed operating costs per operational kW-year."""

    capital_gbp_per_kw_year: float
    fixed_opex_gbp_per_kw_year: float


def _capacity_years(ledger: pd.DataFrame) -> float:
    return float(
        (
            ledger.capacity_mw
            * ledger.discount_factor
            * ledger.get("period_fraction", 1.0)
        ).sum()
        * 1000
    )


def annualised_fixed_cost_breakdown(result: LCOEResult) -> AnnualisedFixedCostBreakdown:
    """Reconcile the fixed-cost headline including any first-period stub."""
    ledger = result.annual_cashflows
    weight = _capacity_years(ledger)
    return AnnualisedFixedCostBreakdown(
        float((ledger.capital_gbp * ledger.discount_factor).sum() / weight),
        float((ledger.fixed_opex_gbp * ledger.discount_factor).sum() / weight),
    )


@dataclass(frozen=True)
class FinanceDescription:
    """Effective hurdle and money conventions of a calculated case."""

    rate: float
    rate_basis: str
    rate_source: str
    nominal_equivalent: float | None
    valuation_date: str
    reporting_period: str | None
    basis: str | None
    inflation_applied: bool


def _legacy_basis(
    finance: FinancialAssumptions, result: LCOEResult
) -> tuple[str | None, str | None]:
    ledger = result.annual_cashflows
    if "price_basis" in ledger:
        return "flat nominal", None
    year = finance.price_base_year
    try:
        overrides = _price_basis_overrides(finance)
    except (TypeError, ValueError):
        return None, None
    if (
        type(year) is int
        and MIN_YEAR <= year <= MAX_YEAR
        and finance.discount_rate_basis == "real"
        and all(
            overrides.get(name, finance.price_basis) == "real"
            for column, name in MONETARY_INPUTS.items()
            if column in ledger and ledger[column].ne(0).any()
        )
    ):
        return "inflation-linked", str(year)
    return None, None


def describe_finance(case: Case, result: LCOEResult) -> FinanceDescription:
    """Describe a result paired with the effective case used to calculate it."""
    finance = _effective_rate(case.plant, case.financial)
    meta = result.pricing_metadata
    basis: str | None
    period: str | None
    valuation = f"{finance.base_year:04d}-01-01"
    source = (
        "plant"
        if case.plant.discount_rate is not None and not finance.use_common_discount_rate
        else "portfolio"
    )
    # Frozen ledgers predate serialized pricing metadata. Their canonical
    # inputs and conversion columns still identify the output convention.
    if meta is None and finance.dated is not None:
        valuation = str(finance.dated["valuation_date"])
        period = str(finance.dated["reporting_price_date"])
        basis = (
            "flat nominal"
            if "index_multiplier" in result.annual_cashflows
            else "inflation-linked"
        )
    elif meta is None and finance.reporting_price_base_year is not None:
        period = str(finance.reporting_price_base_year)
        basis = (
            "flat nominal"
            if "price_basis" in result.annual_cashflows
            else "inflation-linked"
        )
    elif meta is None:
        basis, period = _legacy_basis(finance, result)
    else:
        basis = meta.tariff_basis
        period = meta.reporting_price_date or str(meta.reporting_price_base_year)
        valuation = meta.valuation_date or valuation
        source = meta.discount_rate_source
    equivalent = None
    if finance.discount_rate_basis == "real" and finance.inflation_rate is not None:
        equivalent = float(result.annual_cashflows.nominal_discount_rate.iloc[0])
    return FinanceDescription(
        finance.discount_rate,
        finance.discount_rate_basis,
        source,
        equivalent,
        valuation,
        period,
        basis,
        basis == "flat nominal",
    )

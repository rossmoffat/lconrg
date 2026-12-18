"""Share monetary-comparison conventions across Studio views."""

from collections.abc import Mapping
from numbers import Real
from typing import Any

from lconrg import MAX_YEAR, MIN_YEAR, FinancialAssumptions, PlantSpec

from .evaluation import ValidCase


def constant_money_year(finance: FinancialAssumptions) -> int | None:
    """Confirm a declared real-money case with no omitted basis conversions."""
    if (
        finance.inflation_rate is None
        and type(finance.price_base_year) is int
        and MIN_YEAR <= finance.price_base_year <= MAX_YEAR
        and finance.price_basis == finance.discount_rate_basis == "real"
        and all(basis == "real" for basis in finance.price_basis_overrides.values())
    ):
        return finance.price_base_year
    return None


def price_basis(case: ValidCase) -> str | None:
    """Return the confirmed model output basis, if declared coherently."""
    finance = case.effective_inputs.financial
    if finance.inflation_rate is not None:
        return "Flat nominal GBP per net MWh"
    if (metadata := case.result.pricing_metadata) is not None:
        if metadata.tariff_basis == "flat nominal":
            return "Flat nominal GBP per net MWh"
        ref = metadata.reporting_price_date or metadata.reporting_price_base_year
        return f"Real {ref} GBP per net MWh"
    if (year := constant_money_year(finance)) is not None:
        return f"Real {year} GBP per net MWh"
    return None


def discount_label(plant: PlantSpec, finance: FinancialAssumptions) -> str:
    """Describe the selected hurdle and, if constant, its nominal equivalent."""
    rate, basis, source = (
        finance.discount_rate,
        finance.discount_rate_basis,
        "portfolio",
    )
    if plant.discount_rate is not None and not finance.use_common_discount_rate:
        rate = plant.discount_rate
        basis = plant.discount_rate_basis or basis
        source = "plant"
    label = f"{rate:.2%} {basis} · {source}"
    if basis == "real" and finance.inflation_rate is not None:
        equivalent = (1 + rate) * (1 + finance.inflation_rate) - 1
        return f"{label} · {equivalent:.2%} nominal equivalent"
    return label


def inflation_label(finance: FinancialAssumptions) -> str:
    """Describe the annual rate or the actual/forecast monthly CPI inputs."""
    dated = finance.dated
    if dated is None:
        rate = finance.inflation_rate
        return "Not applied" if rate is None else f"{rate:.2%} per year"
    items = []
    actuals: Mapping[str, Any] | None = dated.get("inflation_actuals")
    if actuals:
        cutoff = max(actuals["months"])
        items.append(f"Monthly UK CPI actuals through {cutoff}")
    forecast = dated.get("inflation_forecast")
    if isinstance(forecast, Mapping):
        items.append("Annual forecast schedule, applied monthly")
    elif isinstance(forecast, Real):
        items.append(f"{float(forecast):.2%} annual forecast, applied monthly")
    return " · ".join(items) if items else "Not applied"


def valuation_label(finance: FinancialAssumptions) -> str:
    """Show the actual valuation date, or the legacy start-of-year convention."""
    if finance.dated is not None:
        return str(finance.dated["valuation_date"])
    return f"Start of {finance.base_year}"


def nominal_rate(case: ValidCase) -> float:
    """Return the nominal rate where the engine performs basis conversion."""
    if (metadata := case.result.pricing_metadata) is not None:
        return metadata.applied_discount_rate
    inputs = case.effective_inputs
    finance = inputs.financial
    if inputs.plant.discount_rate is not None and not finance.use_common_discount_rate:
        rate = inputs.plant.discount_rate
        if (
            inputs.plant.discount_rate_basis == "real"
            and finance.inflation_rate is not None
        ):
            return (1 + rate) * (1 + finance.inflation_rate) - 1
        return rate
    if finance.discount_rate_basis == "real" and finance.inflation_rate is not None:
        return (1 + finance.discount_rate) * (1 + finance.inflation_rate) - 1
    return finance.discount_rate


def comparable(first: ValidCase, second: ValidCase) -> bool:
    """Do not compute a delta for unconfirmed monetary conventions."""
    date_a = first.effective_inputs.financial
    date_b = second.effective_inputs.financial
    return (
        (basis := price_basis(first)) is not None
        and basis == price_basis(second)
        and _valuation(date_a) == _valuation(date_b)
        and (
            date_a.dated is not None
            or date_b.dated is not None
            or date_a.reporting_price_base_year is not None
            or date_b.reporting_price_base_year is not None
            or date_a.price_base_year == date_b.price_base_year
        )
    )


def _valuation(finance: FinancialAssumptions) -> str:
    if finance.dated is not None:
        return str(finance.dated["valuation_date"])
    return f"{finance.base_year:04d}-01-01"

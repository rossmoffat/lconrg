"""Share monetary-comparison conventions across Studio views."""

from collections.abc import Mapping
from numbers import Real
from typing import Any

from lconrg import (
    MAX_YEAR,
    MIN_YEAR,
    ComparisonDecision,
    ComparisonMeasure,
    FinanceDescription,
    FinancialAssumptions,
    compare_results,
    describe_finance,
)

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
    terms = describe_finance(case.effective_inputs, case.result)
    if terms.basis == "flat nominal":
        return "Flat nominal GBP per net MWh"
    if terms.basis == "inflation-linked" and terms.reporting_period is not None:
        return f"Real {terms.reporting_period} GBP per net MWh"
    return None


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
    terms = describe_finance(case.effective_inputs, case.result)
    return terms.rate if terms.nominal_equivalent is None else terms.nominal_equivalent


def result_discount_label(case: ValidCase) -> str:
    """Describe the selected hurdle from the evaluated finance terms."""
    return format_discount(describe_finance(case.effective_inputs, case.result))


def format_discount(terms: FinanceDescription) -> str:
    """Format the same effective rate for live and frozen evidence."""
    label = f"{terms.rate:.2%} {terms.rate_basis} · {terms.rate_source}"
    if terms.nominal_equivalent is not None and terms.rate_basis == "real":
        label += f" · {terms.nominal_equivalent:.2%} nominal equivalent"
    return label


def comparison_decision(
    first: ValidCase,
    second: ValidCase,
    measure: ComparisonMeasure = ComparisonMeasure.LCOE,
    year: int | None = None,
) -> ComparisonDecision:
    """Apply the core policy to evaluated Studio cases."""
    return compare_results(
        first.effective_inputs,
        first.result,
        second.effective_inputs,
        second.result,
        measure=measure,
        delivery_year=year,
    )


def comparable(
    first: ValidCase,
    second: ValidCase,
    measure: ComparisonMeasure = ComparisonMeasure.LCOE,
    year: int | None = None,
) -> bool:
    """Return whether the evaluated cases can be compared for this measure."""
    return comparison_decision(first, second, measure, year).comparable

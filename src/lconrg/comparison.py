"""Shared eligibility decisions for calculated costs and tariffs."""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from .case import Case
from .dated import financial_period
from .reporting import FinanceDescription, describe_finance
from .scenario import LCOEResult


class ComparisonMeasure(StrEnum):
    """Each measure fixes the unit for both sides of a comparison."""

    LCOE = "lcoe"
    FIXED_COST = "fixed_cost"
    SRMC = "srmc"
    FLAT_TARIFF = "flat_tariff"
    INDEXED_TARIFF = "indexed_tariff"


@dataclass(frozen=True)
class ComparisonDecision:
    """Blocking reasons and non-blocking warnings in deterministic order."""

    comparable: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    common_hurdle: bool = False


def _delivery(
    case: Case, result: LCOEResult, year: int | None
) -> tuple[tuple[date, date], ...]:
    plant = case.plant
    operating = range(plant.start_year, plant.start_year + plant.lifetime_years)
    if year is not None and year not in operating:
        return ()
    years = operating[:6] if year is None else range(year, year + 1)
    if result.annual_cashflows.loc[list(years), "generation_mwh"].sum() <= 0:
        return ()
    settings = case.financial.dated or {}
    window = []
    for label in years:
        period = financial_period(label, settings.get("year_end", "12-31"))
        first = settings.get("first_operating_date")
        start = (
            date.fromisoformat(first)
            if label == operating.start and first
            else period.start
        )
        window.append((start, period.end))
    return tuple(window)


def _money_rules(
    left: FinanceDescription, right: FinanceDescription, measure: ComparisonMeasure
) -> list[str]:
    if measure == ComparisonMeasure.FLAT_TARIFF:
        return []
    if measure != ComparisonMeasure.INDEXED_TARIFF:
        if left.basis is None or right.basis is None:
            return ["unknown_basis"]
        if left.basis != right.basis:
            return ["tariff_basis_mismatch"]
        if left.basis == "flat nominal":
            return []
    if left.reporting_period != right.reporting_period:
        return ["reporting_period_mismatch"]
    return []


def compare_results(
    left_case: Case,
    left_result: LCOEResult,
    right_case: Case,
    right_result: LCOEResult,
    *,
    measure: ComparisonMeasure = ComparisonMeasure.LCOE,
    delivery_year: int | None = None,
) -> ComparisonDecision:
    """Check like-for-like results without repricing or changing their hurdles."""
    measure = ComparisonMeasure(measure)
    left = describe_finance(left_case, left_result)
    right = describe_finance(right_case, right_result)
    reasons = _money_rules(left, right, measure)
    warnings = [
        code
        for code, a, b in (
            ("discount_rate_difference", left.rate, right.rate),
            ("discount_basis_difference", left.rate_basis, right.rate_basis),
            ("discount_source_difference", left.rate_source, right.rate_source),
        )
        if a != b
    ]
    if left.valuation_date != right.valuation_date:
        if measure == ComparisonMeasure.SRMC and delivery_year is not None:
            warnings.append("valuation_date_mismatch")
        else:
            reasons.append("valuation_date_mismatch")
    if measure in (ComparisonMeasure.FLAT_TARIFF, ComparisonMeasure.INDEXED_TARIFF):
        if left_result.tariffs is None or right_result.tariffs is None:
            reasons.append("metric_unavailable")
    if measure == ComparisonMeasure.SRMC:
        a = _delivery(left_case, left_result, delivery_year)
        b = _delivery(right_case, right_result, delivery_year)
        if not a or not b:
            reasons.append("metric_unavailable")
        elif a != b:
            reasons.append("delivery_period_mismatch")
    common = (
        left_case.financial.use_common_discount_rate
        and right_case.financial.use_common_discount_rate
        and left.rate == right.rate
        and left.rate_basis == right.rate_basis
    )
    return ComparisonDecision(not reasons, tuple(reasons), tuple(warnings), common)

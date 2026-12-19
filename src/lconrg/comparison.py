"""Shared eligibility decisions for calculated costs and tariffs."""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from math import isfinite
from typing import Literal, overload

from .case import Case
from .dated import financial_period
from .dcf import DCFResult
from .reporting import FinanceDescription, describe_finance
from .scenario import LCOEResult, calendar_year


class ComparisonMeasure(StrEnum):
    """Each measure fixes the unit for both sides of a comparison."""

    LCOE = "lcoe"
    FIXED_COST = "fixed_cost"
    SRMC = "srmc"
    FLAT_TARIFF = "flat_tariff"
    INDEXED_TARIFF = "indexed_tariff"
    NPV = "npv"


@dataclass(frozen=True)
class ComparisonDecision:
    """Blocking reasons and non-blocking warnings in deterministic order."""

    comparable: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    common_hurdle: bool = False


@dataclass(frozen=True)
class DCFComparisonBasis:
    """Declare the annual DCF valuation year and cash-flow price basis.

    Use the project's base year as the valuation year. Real cash flows
    require a common reference price year. Nominal cash flows have no
    reference price year.
    """

    valuation_year: int
    price_basis: Literal["nominal", "real"]
    price_base_year: int | None = None

    def __post_init__(self) -> None:
        """Validate the declared annual basis."""
        if self.price_basis not in ("nominal", "real"):
            raise ValueError("Price basis must be nominal or real.")
        if (self.price_basis == "real") != (self.price_base_year is not None):
            raise ValueError("A price base year is required only for real cash flows.")
        valuation_year = calendar_year(self.valuation_year)
        price_year = (
            calendar_year(self.price_base_year)
            if self.price_base_year is not None
            else None
        )
        if not 1 <= valuation_year <= 9999 or (
            price_year is not None and not 1 <= price_year <= 9999
        ):
            raise ValueError("Comparison years must be from 1 to 9999.")
        object.__setattr__(self, "valuation_year", valuation_year)
        object.__setattr__(self, "price_base_year", price_year)


@dataclass(frozen=True)
class DCFComparisonDecision(ComparisonDecision):
    """Compatibility and right-minus-left NPV in the common currency."""

    npv_delta: float | None = None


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


@overload
def compare_results(
    left_case: Case,
    left_result: LCOEResult,
    right_case: Case,
    right_result: LCOEResult,
    *,
    measure: ComparisonMeasure = ComparisonMeasure.LCOE,
    delivery_year: int | None = None,
) -> ComparisonDecision: ...


@overload
def compare_results(
    left_case: DCFComparisonBasis,
    left_result: DCFResult,
    right_case: DCFComparisonBasis,
    right_result: DCFResult,
    *,
    measure: Literal[ComparisonMeasure.NPV] = ComparisonMeasure.NPV,
) -> DCFComparisonDecision: ...


def compare_results(
    left_case: Case | DCFComparisonBasis,
    left_result: LCOEResult | DCFResult,
    right_case: Case | DCFComparisonBasis,
    right_result: LCOEResult | DCFResult,
    *,
    measure: ComparisonMeasure | None = None,
    delivery_year: int | None = None,
) -> ComparisonDecision:
    """Check like-for-like results without repricing or changing their hurdles.

    Pass each LCOE result with its effective case. Pass each annual DCF
    result with its declared comparison basis to compare project NPVs.
    """
    if (
        isinstance(left_case, DCFComparisonBasis)
        and isinstance(right_case, DCFComparisonBasis)
        and isinstance(left_result, DCFResult)
        and isinstance(right_result, DCFResult)
    ):
        if measure not in (None, ComparisonMeasure.NPV) or delivery_year is not None:
            raise ValueError("Annual DCF comparisons use NPV over the full horizon.")
        return _compare_dcf(left_case, left_result, right_case, right_result)
    if not (
        isinstance(left_case, Case)
        and isinstance(right_case, Case)
        and isinstance(left_result, LCOEResult)
        and isinstance(right_result, LCOEResult)
    ):
        raise ValueError("Supply matching cases and results for one calculation type.")
    measure = ComparisonMeasure.LCOE if measure is None else ComparisonMeasure(measure)
    if measure == ComparisonMeasure.NPV:
        raise ValueError("NPV comparisons require annual DCF results.")
    return _compare_lcoe(
        left_case, left_result, right_case, right_result, measure, delivery_year
    )


def _compare_dcf(
    left: DCFComparisonBasis,
    left_result: DCFResult,
    right: DCFComparisonBasis,
    right_result: DCFResult,
) -> DCFComparisonDecision:
    reasons = [
        code
        for code, a, b in (
            (
                "reporting_currency_mismatch",
                left_result.currency,
                right_result.currency,
            ),
            ("price_basis_mismatch", left.price_basis, right.price_basis),
            ("valuation_date_mismatch", left.valuation_year, right.valuation_year),
        )
        if a != b
    ]
    if (
        left.price_basis == right.price_basis
        and left.price_base_year != right.price_base_year
    ):
        reasons.append("reporting_period_mismatch")
    if not left_result.annual_cashflows.index.equals(
        right_result.annual_cashflows.index
    ):
        reasons.append("horizon_mismatch")
    if reasons:
        return DCFComparisonDecision(False, tuple(reasons), ())
    delta = right_result.npv - left_result.npv
    if not isfinite(delta):
        return DCFComparisonDecision(False, ("metric_unavailable",), ())
    return DCFComparisonDecision(True, (), (), npv_delta=delta)


def _compare_lcoe(
    left_case: Case,
    left_result: LCOEResult,
    right_case: Case,
    right_result: LCOEResult,
    measure: ComparisonMeasure,
    delivery_year: int | None,
) -> ComparisonDecision:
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

"""Evaluate and compare measures for an already resolved pair of cases."""

from dataclasses import asdict, dataclass
from math import isfinite

from ._ledger import _cost_columns
from .case import Case
from .comparison import DCFComparisonBasis, compare_results
from .dcf import DCFResult
from .measures import (
    CapacityQuote,
    ProjectMeasure,
    _CapacityRequest,
    _project_measure,
    _shared_ledgers,
)
from .portfolio import PortfolioEntry
from .reporting import describe_finance
from .scenario import LCOEResult, _value_lcoe, _ZeroGenerationError, calculate_lcoe


@dataclass(frozen=True)
class _Valuation:
    entry: PortfolioEntry
    lcoe: LCOEResult | None
    project: ProjectMeasure | None
    repriced: DCFResult | None
    unavailable_quote: str | None

    def report(self, measures: tuple[str, ...]) -> dict:
        record = self.project.to_dict() if self.project is not None else {}
        if self.unavailable_quote is not None:
            record["capacity_unavailable_reason"] = self.unavailable_quote
        if "lcoe" in measures:
            record["lcoe"] = self._lcoe_report()
        return record

    def _lcoe_report(self) -> dict | None:
        result, case = self.lcoe, self.entry.case
        if result is None or case is None:
            return None
        annual = result.annual_cashflows
        columns = [
            *_cost_columns(annual),
            "generation_mwh",
            "discount_factor",
            "discounted_generation_mwh",
            "discounted_cost_gbp",
        ]
        return {
            "value": result.lcoe_gbp_per_mwh,
            "unit": "GBP/net MWh",
            "finance": asdict(describe_finance(case, result)),
            "annual_cashflows": annual[columns].reset_index().to_dict("records"),
        }


def _evaluate(
    name: str,
    entry: PortfolioEntry,
    measures: tuple[str, ...],
    capacity: _CapacityRequest | None,
) -> _Valuation:
    if entry.revenue_schedules:
        raise ValueError("Revenue schedules are not supported by refresh comparisons.")
    pricing, annual, dcf_ledger = _shared_ledgers(entry)
    levelised = None
    case = entry.case
    if "lcoe" in measures and case is not None:
        try:
            if pricing is not None and annual is not None:
                levelised = _value_lcoe(pricing, annual, include_inflation_audit=False)
            else:
                levelised = calculate_lcoe(case.plant, case.scenario, case.financial)
        except _ZeroGenerationError:
            pass
    project = repriced = unavailable = None
    if entry.dcf_project is not None and (
        "project-npv" in measures or capacity is not None
    ):
        project, repriced, unavailable = _project_measure(
            name, entry, dcf_ledger, capacity, allow_unavailable_quote=True
        )
    elif capacity is not None:
        unavailable = "capacity_project_unavailable"
    return _Valuation(entry, levelised, project, repriced, unavailable)


def _decision(
    left: float | None,
    right: float | None,
    unit: str | None,
    reasons: list[str],
    warnings: tuple[str, ...] = (),
) -> dict:
    delta = None
    if left is None or right is None:
        if "metric_unavailable" not in reasons:
            reasons.append("metric_unavailable")
    elif not reasons:
        change = right - left
        if isfinite(change):
            delta = change
        else:
            reasons.append("metric_unavailable")
    return {
        "unit": unit,
        "base": left,
        "alternative": right,
        "delta": delta,
        "comparable": not reasons,
        "reasons": reasons,
        "warnings": list(warnings),
    }


def _lcoe_decision(left: _Valuation, right: _Valuation) -> dict:
    a, b = left.lcoe, right.lcoe
    left_case, right_case = left.entry.case, right.entry.case
    reasons: list[str] = []
    warnings: tuple[str, ...] = ()
    if (
        left_case is not None
        and right_case is not None
        and a is not None
        and b is not None
    ):
        decision = compare_results(left_case, a, right_case, b)
        reasons.extend(decision.reasons)
        warnings = decision.warnings
        extra = _lcoe_compatibility(left_case, a, right_case, b, warnings)
        reasons.extend(reason for reason in extra if reason not in reasons)
    for side, result in (("base", left), ("alternative", right)):
        if result.lcoe is None:
            reason = (
                "plant_not_applicable"
                if result.entry.case is None
                else "zero_generation"
            )
            reasons.append(f"{side}:{reason}")
    if (left.entry.shared_annual_costs is None) != (
        right.entry.shared_annual_costs is None
    ):
        reasons.append("cost_model_mismatch")
    return _decision(
        a.lcoe_gbp_per_mwh if a is not None else None,
        b.lcoe_gbp_per_mwh if b is not None else None,
        "GBP/net MWh",
        reasons,
        warnings,
    )


def _lcoe_compatibility(
    left_case: Case,
    left: LCOEResult,
    right_case: Case,
    right: LCOEResult,
    warnings: tuple[str, ...],
) -> list[str]:
    reasons = []
    if not left.annual_cashflows.index.equals(right.annual_cashflows.index) or (
        (left_case.plant.start_year, left_case.plant.lifetime_years)
        != (right_case.plant.start_year, right_case.plant.lifetime_years)
    ):
        reasons.append("horizon_mismatch")
    left_finance = describe_finance(left_case, left)
    right_finance = describe_finance(right_case, right)
    if (
        "discount_rate_difference" in warnings
        or left_finance.nominal_equivalent != right_finance.nominal_equivalent
    ):
        reasons.append("discount_rate_mismatch")
    if "discount_basis_difference" in warnings:
        reasons.append("discount_basis_mismatch")
    if left_finance.reporting_period != right_finance.reporting_period:
        reasons.append("reporting_period_mismatch")
    left_dates = left_case.financial.dated or {}
    right_dates = right_case.financial.dated or {}
    if (
        bool(left_dates) != bool(right_dates)
        or left_dates.get("year_end", "12-31") != right_dates.get("year_end", "12-31")
        or left_dates.get("first_operating_date")
        != right_dates.get("first_operating_date")
    ):
        reasons.append("delivery_period_mismatch")
    return reasons


def _basis(value: ProjectMeasure) -> DCFComparisonBasis | None:
    if value.cash_flow_basis == "nominal":
        return DCFComparisonBasis(value.valuation_year, "nominal")
    if value.cash_flow_basis == "real" and value.price_base_year is not None:
        return DCFComparisonBasis(value.valuation_year, "real", value.price_base_year)
    return None


def _dcf_checks(
    left: _Valuation,
    right: _Valuation,
    a_result: DCFResult | None,
    b_result: DCFResult | None,
) -> tuple[list[str], tuple[str, ...]]:
    a, b = left.project, right.project
    if a is None or b is None:
        return ["metric_unavailable"], ()
    left_basis, right_basis = _basis(a), _basis(b)
    reasons: list[str] = []
    warnings: tuple[str, ...] = ()
    if left_basis is None or right_basis is None:
        reasons.append("unknown_basis")
    if a_result is None or b_result is None:
        reasons.append("metric_unavailable")
    elif left_basis is not None and right_basis is not None:
        decision = compare_results(left_basis, a_result, right_basis, b_result)
        reasons.extend(decision.reasons)
        warnings = decision.warnings
    if a.discount_rate != b.discount_rate:
        reasons.append("discount_rate_mismatch")
    if a.discount_rate_basis != b.discount_rate_basis:
        reasons.append("discount_basis_mismatch")
    if {name: stream["kind"] for name, stream in a.receipts.items()} != {
        name: stream["kind"] for name, stream in b.receipts.items()
    }:
        reasons.append("receipt_scope_mismatch")
    if (left.entry.shared_annual_costs is None) != (
        right.entry.shared_annual_costs is None
    ):
        reasons.append("cost_model_mismatch")
    return reasons, warnings


def _npv_decision(left: _Valuation, right: _Valuation) -> dict:
    a, b = left.project, right.project
    reasons, warnings = _dcf_checks(
        left,
        right,
        a.base if a is not None else None,
        b.base if b is not None else None,
    )
    for side, result in (("base", a), ("alternative", b)):
        if result is None:
            reasons.append(f"{side}:project_not_applicable")
        elif result.base is None:
            reasons.append(f"{side}:project_forecast_missing")
    unit = (
        a.currency
        if a is not None and b is not None and a.currency == b.currency
        else None
    )
    return _decision(
        a.npv if a is not None else None,
        b.npv if b is not None else None,
        unit,
        reasons,
        warnings,
    )


def _capacity_decision(left: _Valuation, right: _Valuation) -> dict:
    a, b = left.project, right.project
    a_quote = a.quote if a is not None else None
    b_quote = b.quote if b is not None else None
    reasons, warnings = _dcf_checks(left, right, left.repriced, right.repriced)
    for side, result in (("base", left), ("alternative", right)):
        if result.unavailable_quote is not None:
            reasons.append(f"{side}:{result.unavailable_quote}")
    if a_quote is not None and b_quote is not None:
        if a_quote.target != b_quote.target:
            reasons.append("capacity_target_mismatch")
        if _paid_term(left, a_quote) != _paid_term(right, b_quote):
            reasons.append("capacity_term_mismatch")
        if (a_quote.quote_basis, a_quote.index_name, a_quote.index_reference_year) != (
            b_quote.quote_basis,
            b_quote.index_name,
            b_quote.index_reference_year,
        ):
            reasons.append("capacity_index_mismatch")
    unit = (
        f"{a.currency}/billed kW-year"
        if a is not None and b is not None and a.currency == b.currency
        else None
    )
    return _decision(
        a_quote.rate_per_kw_year if a_quote is not None else None,
        b_quote.rate_per_kw_year if b_quote is not None else None,
        unit,
        reasons,
        warnings,
    )


def _paid_term(
    value: _Valuation, quote: CapacityQuote
) -> tuple[int, int, set[int], dict[int, float] | None]:
    receipts = value.entry.annual_receipts or {}
    stream = receipts.get("streams", {}).get(quote.target, {})
    fractions = stream.get("paid_year_fraction")
    in_window = (
        {
            int(year): fraction
            for year, fraction in fractions.items()
            if int(year) in quote.billed_kw
        }
        if fractions is not None
        else None
    )
    paid_years = {year for year, kw in quote.billed_kw.items() if kw > 0}
    return quote.start_year, quote.term_years, paid_years, in_window


_DECISIONS = {
    "lcoe": _lcoe_decision,
    "project-npv": _npv_decision,
    "capacity-break-even": _capacity_decision,
}

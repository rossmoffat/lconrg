"""Headless single-project valuation and capacity replacement."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ._pricing import ResolvedPricing, resolve_pricing
from ._receipts import (
    _constant_forecast,
    _describe_receipts,
    _MissingReceiptForecast,
    _ReceiptStream,
    _total_receipts,
)
from .case import Case
from .dated import InflationAuditRow, Timeline, financial_period
from .dcf import (
    DCFProject,
    DCFResult,
    _break_even_price,
    _calculate_dcf,
    _capacity_weight,
    _prepare_capacity_valuation,
    _price_capacity,
    _repricing_tolerance,
    _revenue_weight,
    _validate_repriced_npv,
)
from .fx import _finite
from .portfolio import (
    PortfolioEntry,
    _dated_member_costs,
    _dcf_hurdle_source,
    _project_receipts,
    _value_receipt_streams,
    load_portfolio,
)
from .scenario import calendar_year
from .shared_costs import SharedAnnualCosts, _dcf_cost_ledger, _resolve_shared_costs


@dataclass(frozen=True, slots=True)
class CapacityQuote:
    """Price that replaces one capacity forecast within a payment window.

    The flat rate uses the project cash-flow basis. The indexed rate uses
    the specified index reference. Both produce payments in project currency.

    Attributes
    ----------
    target : str
        Identifier of the capacity stream being replaced.
    start_year : int
        First payment year in the replacement window, inclusive.
    term_years : int
        Number of calendar years in the window, including any unpaid years.
    billed_kw : dict of int to float
        Effective billed kW by year within the window after any eligibility
        factors and paid-year fractions. An unpaid year has zero billed kW.
    residual_cost_pv : float
        Signed cost PV less retained receipt PV at the valuation year,
        after removing the target receipts inside the window.
    discounted_kw_years : float
        Billed kW-years weighted by each payment year's discount factor.
        For an indexed quote the weight also includes the year's index
        multiplier.
    rate_per_kw_year : float
        Full replacement rate per billed kW-year, equal to residual cost PV
        divided by discounted billed kW-years. The rate may be negative.
    repriced_npv : float
        Project NPV after applying the unrounded replacement rate. It is
        checked against zero within numerical tolerance.
    assumed_rate_per_kw_year : float or None
        Comparable forecast rate per billed kW-year. A flat quote reports
        a constant forecast in the project cash-flow basis. An indexed quote
        reports an explicitly indexed forecast on the same terms. If no
        comparable forecast is supplied, this is None.
    difference_per_kw_year : float or None
        Full replacement rate minus the comparable forecast rate, or None.
    quote_basis : {'flat', 'indexed'}
        Whether the rate is applied directly or multiplied by the supplied index.
    index_name : str or None
        Name of the index for an indexed quote. None for a flat quote.
    index_reference_year : int or None
        Reference year of the supplied index. This may differ from the
        real price base year and the valuation year. None for a flat quote.
    index_multipliers : dict of int to float or None
        Payment-year factors for the replacement window. Multiply the
        indexed quote by a year's factor and billed kW to get that year's
        payment. None for a flat quote.
    """

    target: str
    start_year: int
    term_years: int
    billed_kw: dict[int, float]
    residual_cost_pv: float
    discounted_kw_years: float
    rate_per_kw_year: float
    repriced_npv: float
    assumed_rate_per_kw_year: float | None
    difference_per_kw_year: float | None
    quote_basis: str = "flat"
    index_name: str | None = None
    index_reference_year: int | None = None
    index_multipliers: dict[int, float] | None = None


@dataclass(frozen=True, slots=True)
class CapacitySettlement:
    """Service eligibility and nominal cash for one target forecast period."""

    service_year: int
    in_window: bool
    eligible: bool
    settlement_date: str
    billed_kw_years: float | None
    forecast_cash: float | None
    retained_forecast_cash: float | None
    quote_multiplier: float | None
    nominal_discount_factor: float | None
    reporting_discount_factor: float | None
    weighted_billed_kw_years: float
    replacement_cash: float
    replacement_pv: float


@dataclass(frozen=True, slots=True, kw_only=True)
class DatedCapacityQuote(CapacityQuote):
    """Capacity quote in nominal payment terms with exact settlement evidence.

    The inherited window is in service years. The denominator and the retained
    and repriced NPVs all use the DCF reporting basis.
    """

    valuation_date: str
    reporting_price_date: str | None
    retained_npv: float
    npv_tolerance: float
    settlements: tuple[CapacitySettlement, ...]
    quote_cash_flow_basis: str = "nominal"


@dataclass(frozen=True, slots=True)
class ProjectMeasure:
    """Annual valuation conventions, base cash flows and any capacity quote.

    Attributes
    ----------
    case : str
        Selected portfolio member identifier.
    measure : {'project-npv', 'capacity-break-even'}
        Requested calculation.
    currency : {'GBP', 'EUR', 'USD'}
        Project currency, in major units.
    cash_flow_basis : {'real', 'nominal'} or None
        Purchasing-power convention of project cash flows. None means
        the input did not declare a basis.
    price_base_year : int or None
        Common purchasing-power year declared by the receipt or shared
        cost inputs, if present. Nominal cash has no common price year.
    valuation_year : int
        Year to which project cash is discounted.
    discount_rate : float
        Selected annual hurdle as a fraction.
    discount_rate_basis : {'real', 'nominal'} or None
        Basis of the selected hurdle, if declared.
    discount_rate_source : str or None
        Origin of the reported hurdle, if the basis was declared.
    base : DCFResult or None
        DCF at the original forecast, including original capacity receipts.
        A quote can be available without a base result when the target's
        forecast price is absent for positive billed kW inside the
        replacement window.
    receipts : dict
        Input stream audit keyed by identifier. Annual cash is keyed by
        year strings. Missing capacity cash is None, distinct from a zero
        forecast. Capacity streams include the full billed kW schedule
        and the supplied indexation when available. Market profit includes
        its coverage, billing quantity and DCF cost deductions avoided.
    quote : CapacityQuote or None
        Full replacement results. None for a project NPV-only request.
    cost_inflation_audit : tuple of InflationAuditRow
        Source-to-payment CPI conversions for dated real-hurdle projects.
    repriced : DCFResult or None
        Full repriced ledger for dated capacity replacement.
    """

    case: str
    measure: str
    currency: str
    cash_flow_basis: str | None
    price_base_year: int | None
    valuation_year: int
    discount_rate: float
    discount_rate_basis: str | None
    discount_rate_source: str | None
    base: DCFResult | None
    receipts: dict[str, dict]
    quote: CapacityQuote | None
    cost_inflation_audit: tuple[InflationAuditRow, ...] = ()
    repriced: DCFResult | None = None

    @property
    def npv(self) -> float | None:
        """Return base forecast NPV in project currency, or None if unavailable."""
        return self.base.npv if self.base is not None else None

    def to_dict(self) -> dict:
        """Return the same machine-readable data as the portfolio CLI."""
        result = {
            field: getattr(self, field)
            for field in (
                "case",
                "measure",
                "currency",
                "cash_flow_basis",
                "price_base_year",
                "valuation_year",
                "discount_rate",
                "discount_rate_basis",
                "discount_rate_source",
                "receipts",
                "npv",
            )
        }
        result["annual_cashflows"] = (
            self.base.annual_cashflows.reset_index().to_dict("records")
            if self.base
            else None
        )
        dated = self.base if self.base is not None else self.repriced
        if dated is not None and dated.valuation_date is not None:
            result["valuation_date"] = dated.valuation_date
            if dated.reporting_price_date is not None:
                result["reporting_price_date"] = dated.reporting_price_date
                result["cost_inflation_audit"] = [
                    {**asdict(row), "cost_lines": list(row.cost_lines)}
                    for row in self.cost_inflation_audit
                ]
        quote = None
        if self.quote is not None:
            quote = asdict(self.quote)
            quote["billed_kw"] = {
                str(year): kw for year, kw in self.quote.billed_kw.items()
            }
            if self.quote.index_multipliers is not None:
                quote["index_multipliers"] = {
                    str(year): factor
                    for year, factor in self.quote.index_multipliers.items()
                }
            if isinstance(self.quote, DatedCapacityQuote):
                quote["settlements"] = [asdict(row) for row in self.quote.settlements]
        if self.repriced is not None:
            result["repriced_cashflows"] = (
                self.repriced.annual_cashflows.reset_index().to_dict("records")
            )
        result["quote"] = quote
        return result


def _member(
    portfolio: str | Path | Mapping[str, PortfolioEntry], case: str | None
) -> tuple[str, PortfolioEntry]:
    entries = (
        load_portfolio(portfolio) if isinstance(portfolio, str | Path) else portfolio
    )
    if not isinstance(entries, Mapping) or not entries:
        raise ValueError("Provide a manifest or nonempty mapping of named entries.")
    if case is None:
        if len(entries) != 1:
            raise ValueError("Select a portfolio case explicitly.")
        case = next(iter(entries))
    if case not in entries:
        raise ValueError(f"Unknown portfolio case {case!r}.")
    entry = entries[case]
    if not isinstance(entry, PortfolioEntry):
        raise ValueError(f"Case {case!r} must be a PortfolioEntry.")
    return case, entry


def _shared_ledgers(
    entry: PortfolioEntry,
) -> tuple[ResolvedPricing | None, pd.DataFrame | None, pd.DataFrame | None]:
    shared = entry.shared_annual_costs
    if shared is None:
        return None, None, None
    case = entry.case
    project = entry.dcf_project
    if (
        not isinstance(shared, SharedAnnualCosts)
        or not isinstance(case, Case)
        or project is None
    ):
        raise ValueError("Shared annual costs require a plant case and DCF project.")
    if shared.dcf_valuation_date is not None:
        raise ValueError("Annual comparisons do not support dated shared costs.")
    pricing = resolve_pricing(case.plant, case.financial, scenario=case.scenario)
    annual, ledger = _resolve_shared_costs(case, project, shared, pricing)
    return pricing, annual, ledger


class _QuoteUnavailable(ValueError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class _CapacityRequest:
    target: str | None
    start_year: int | None
    term_years: int | None
    quote_basis: str | None

    def years(self) -> range:
        start, term = self.start_year, self.term_years
        if type(start) is not int or type(term) is not int or term <= 0:
            raise ValueError(
                "Provide an integer start year and positive term in years."
            )
        if start < 1 or start + term - 1 > 9999:
            raise ValueError("Capacity window is outside calendar years 1 to 9999.")
        return range(start, start + term)


def _contract(
    streams: dict[str, _ReceiptStream], target: str | None
) -> tuple[str, _ReceiptStream]:
    capacity = {
        key: stream for key, stream in streams.items() if stream.kind == "capacity"
    }
    if target is None:
        if len(capacity) != 1:
            raise _QuoteUnavailable(
                "capacity_target_unavailable",
                "Select one named capacity stream explicitly.",
            )
        target = next(iter(capacity))
    if target not in capacity:
        raise _QuoteUnavailable(
            "capacity_target_unavailable", f"Unknown capacity stream {target!r}."
        )
    return target, capacity[target]


def _window(stream: _ReceiptStream, years: range) -> dict[int, float]:
    if missing := sorted(set(years) - stream.billed_kw.keys()):
        raise _QuoteUnavailable(
            "capacity_term_unavailable",
            "Capacity window requires a billed kW value for every payment year. "
            f"Missing years: {missing}.",
        )
    return {year: stream.billed_kw[year] for year in years}


def _quote_capacity(
    project: DCFProject,
    ledger: pd.DataFrame | None,
    streams: dict[str, _ReceiptStream],
    target: str,
    capacity: dict[int, float],
    quote_basis: str,
) -> tuple[CapacityQuote, DCFResult]:
    selected = streams[target]
    index = selected.index if quote_basis == "indexed" else None
    if quote_basis == "indexed" and index is None:
        raise _QuoteUnavailable(
            "capacity_index_unavailable",
            "Indexed capacity quotes require indexation for the target stream.",
        )
    factors = {year: index.multipliers[year] for year in capacity} if index else None
    retained = _total_receipts(streams, target, frozenset(capacity))
    stripped, residual, billed = _prepare_capacity_valuation(
        replace(project, revenue=retained), capacity, ledger
    )
    weight, multipliers = _capacity_weight(residual, billed, factors)
    rate, payments = _price_capacity(
        stripped, residual, billed, weight, multipliers, ledger
    )
    if index is not None:
        assumed_rate = selected.indexed_price
    elif selected.indexed_price is None:
        assumed_rate = _constant_forecast(selected, capacity)
    else:
        assumed_rate = None
    assumed_difference = (
        _finite(rate - assumed_rate, "Capacity rate difference")
        if assumed_rate is not None
        else None
    )
    replacement = replace(
        selected,
        cash=selected.cash | dict.fromkeys(capacity, 0.0) | payments,
        missing_price_years=frozenset(),
    )
    repriced = _calculate_dcf(
        replace(project, revenue=_total_receipts(streams | {target: replacement})),
        ledger,
    )
    _validate_repriced_npv(
        repriced.npv,
        -residual.npv,
        "Named capacity replacement cannot be represented with zero project NPV.",
    )
    quote = CapacityQuote(
        target,
        min(capacity),
        len(capacity),
        capacity,
        -residual.npv,
        weight,
        rate,
        repriced.npv,
        assumed_rate,
        assumed_difference,
        quote_basis,
        index.name if index else None,
        index.reference_year if index else None,
        factors,
    )
    return quote, repriced


def _window_cash(stream: _ReceiptStream, cash: dict[int, float]) -> _ReceiptStream:
    return replace(
        stream,
        cash=stream.cash | cash,
        missing_price_years=stream.missing_price_years - cash.keys(),
    )


def _dated_capacity_quote(
    entry: PortfolioEntry,
    project: DCFProject,
    ledger: pd.DataFrame | None,
    streams: dict[str, _ReceiptStream],
    request: _CapacityRequest,
    timeline: Timeline,
) -> tuple[DatedCapacityQuote, DCFResult]:
    target, stream = _contract(streams, request.target)
    years = request.years()
    if stream.uses_plant_capacity:
        raise ValueError(
            "Dated capacity requires explicit billed quantities or contracted MW."
        )
    if missing := sorted(set(years) - stream.billed_kw.keys()):
        raise ValueError(
            f"Dated capacity requires billed kW-years for service years {missing}."
        )
    capacity = {year: stream.billed_kw[year] for year in years}
    eligible = {year: amount for year, amount in capacity.items() if amount > 0}
    if not eligible:
        raise ValueError("Discounted billed capacity must be positive.")
    basis = request.quote_basis or "flat"
    index = stream.index if basis == "indexed" else None
    if basis == "indexed" and index is None:
        raise ValueError(
            "Indexed capacity quotes require indexation for the target stream."
        )
    multipliers = {year: index.multipliers[year] if index else 1.0 for year in eligible}
    retained_streams = streams | {
        target: _window_cash(stream, dict.fromkeys(eligible, 0.0))
    }
    retained = _value_receipt_streams(
        entry, project, ledger, retained_streams, timeline
    )

    service_years = sorted(capacity.keys() | stream.cash.keys())
    dates = {
        year: (
            stream.settlement_dates[year]
            if year in stream.settlement_dates
            else financial_period(year, timeline.year_end).end
        ).isoformat()
        for year in service_years
    }
    cashflows = retained.annual_cashflows.reset_index().set_index(
        ["year", "payment_date"]
    )
    reporting_factors = cashflows["discount_factor"]
    nominal_factors = cashflows.get("nominal_discount_factor", reporting_factors)
    dates_by_year = {year: (year, dates[year]) for year in service_years}
    volumes = np.array(list(eligible.values()))
    index_factors = np.array(list(multipliers.values()))
    discount = np.array(
        [reporting_factors.loc[dates_by_year[year]] for year in eligible]
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        weights = (volumes * discount) * index_factors
    weight = _revenue_weight(weights, volumes, "Discounted billed capacity")
    rate, replacement = _break_even_price(
        -retained.npv, weight, volumes, index_factors, "capacity rate"
    )
    payments = dict(zip(eligible, map(float, replacement), strict=True))
    period_weights = dict(zip(eligible, map(float, weights), strict=True))
    repriced = _value_receipt_streams(
        entry,
        project,
        ledger,
        streams | {target: _window_cash(stream, payments)},
        timeline,
    )
    _validate_repriced_npv(
        repriced.npv,
        retained.npv,
        "Dated capacity replacement cannot be represented with zero project NPV.",
    )
    settlements = tuple(
        CapacitySettlement(
            service_year=year,
            in_window=year in years,
            eligible=year in eligible,
            settlement_date=dates[year],
            billed_kw_years=stream.billed_kw.get(year),
            forecast_cash=stream.cash.get(year),
            retained_forecast_cash=0.0 if year in eligible else stream.cash.get(year),
            quote_multiplier=multipliers.get(year),
            nominal_discount_factor=nominal_factors.get(dates_by_year[year]),
            reporting_discount_factor=reporting_factors.get(dates_by_year[year]),
            weighted_billed_kw_years=period_weights.get(year, 0.0),
            replacement_cash=payments.get(year, 0.0),
            replacement_pv=(
                payments[year] * reporting_factors.loc[dates_by_year[year]]
                if year in eligible
                else 0.0
            ),
        )
        for year in service_years
    )
    return DatedCapacityQuote(
        target=target,
        start_year=years.start,
        term_years=len(years),
        billed_kw=capacity,
        residual_cost_pv=-retained.npv,
        discounted_kw_years=weight,
        rate_per_kw_year=rate,
        repriced_npv=repriced.npv,
        assumed_rate_per_kw_year=None,
        difference_per_kw_year=None,
        quote_basis=basis,
        index_name=index.name if index else None,
        index_reference_year=index.reference_year if index else None,
        index_multipliers={year: index.multipliers[year] for year in years}
        if index
        else None,
        valuation_date=timeline.valuation.isoformat(),
        reporting_price_date=retained.reporting_price_date,
        retained_npv=retained.npv,
        npv_tolerance=_repricing_tolerance(retained.npv),
        settlements=settlements,
    ), repriced


def calculate_measure(
    portfolio: str | Path | Mapping[str, PortfolioEntry],
    *,
    measure: str,
    case: str | None = None,
    target: str | None = None,
    start_year: int | None = None,
    term_years: int | None = None,
    quote_basis: str | None = None,
) -> ProjectMeasure:
    """Value a project or quote a flat or indexed annual capacity replacement.

    Dated shared GBP projects support nominal and real hurdles for project NPV
    with aggregate nominal or named source-basis receipts. For a real hurdle,
    NPV is expressed in the declared reporting price month.
    Capacity replacement excludes the target forecast for the requested
    service years for dated DCF (payment years for annual DCF) and keeps
    all other cash, including the same contract
    outside the window. A missing forecast price for positive billed kW
    inside the target window leaves base NPV unavailable.
    Market profit can replace gross energy receipts and matching fuel and
    carbon emissions charges in either measure.
    A flat quote uses the project's real or nominal cash-flow basis.
    An indexed quote uses the target's index reference and applicable factors.
    Dated quotes use nominal payment terms, with any explicit settlement_dates
    from the target independently of the service-year window. The denominator
    and repriced NPV use the same reporting basis.

    Parameters
    ----------
    portfolio : str, pathlib.Path or mapping
        Manifest path or loaded entries indexed by case name.
    measure : {'project-npv', 'capacity-break-even'}
        Value the base forecast or solve a named capacity replacement.
    case : str or None, optional
        Required when the portfolio has more than one member.
    target : str or None, optional
        Capacity stream to replace. Defaults to the sole capacity stream
        when the selected case has exactly one.
    start_year : int or None, optional
        First service year for dated DCF or payment year for annual DCF, inclusive.
    term_years : int or None, optional
        Positive number of calendar years to replace. Start and term are
        required for capacity replacement. Supply billed kW for each year.
    quote_basis : {'flat', 'indexed'} or None, optional
        Capacity quote convention. Defaults to flat when omitted. Indexed
        requires the selected capacity stream to declare its indexation.

    Returns
    -------
    ProjectMeasure
        Base valuation when available, receipt audit and any requested quote.

    Raises
    ------
    ValueError
        If the selection, project or payment window is invalid, retained
        receipt forecasts are incomplete, or repricing does not reconcile.
    """
    if measure not in ("project-npv", "capacity-break-even"):
        raise ValueError(f"Unknown project measure {measure!r}.")
    if measure == "project-npv" and any(
        value is not None for value in (target, start_year, term_years, quote_basis)
    ):
        raise ValueError(
            "Capacity target, term and quote basis apply only to capacity-break-even."
        )
    if quote_basis not in (None, "flat", "indexed"):
        raise ValueError("Capacity quote basis must be flat or indexed.")
    request = (
        _CapacityRequest(target, start_year, term_years, quote_basis)
        if measure == "capacity-break-even"
        else None
    )
    name, entry = _member(portfolio, case)
    shared = entry.shared_annual_costs
    if isinstance(shared, SharedAnnualCosts) and shared.dcf_valuation_date is not None:
        plant_case, project = entry.case, entry.dcf_project
        if not isinstance(plant_case, Case) or not isinstance(project, DCFProject):
            raise ValueError("Dated shared costs require a plant case and DCF project.")
        pricing = resolve_pricing(
            plant_case.plant, plant_case.financial, scenario=plant_case.scenario
        )
        schedule = _dated_member_costs(
            entry,
            plant_case,
            project,
            shared,
            pricing,
            include_inflation_audit=project.discount_rate_basis == "real",
        )
        result, _, _ = _project_measure(
            name,
            entry,
            _dcf_cost_ledger(schedule.nominal),
            request,
            timeline=schedule.dcf_timeline,
        )
        return replace(result, cost_inflation_audit=schedule.audit)

    _, _, ledger = _shared_ledgers(entry)
    result, _, _ = _project_measure(name, entry, ledger, request)
    return result


def _selected_capacity(
    project: DCFProject,
    ledger: pd.DataFrame | None,
    streams: dict[str, _ReceiptStream],
    request: _CapacityRequest,
) -> tuple[CapacityQuote, DCFResult]:
    target, selected = _contract(streams, request.target)
    capacity = _window(selected, request.years())
    if not any(capacity.values()):
        raise _QuoteUnavailable(
            "capacity_unpaid", "Discounted billed capacity must be positive."
        )
    return _quote_capacity(
        project, ledger, streams, target, capacity, request.quote_basis or "flat"
    )


def _project_measure(
    name: str,
    entry: PortfolioEntry,
    ledger: pd.DataFrame | None,
    capacity_request: _CapacityRequest | None,
    *,
    allow_unavailable_quote: bool = False,
    timeline: Timeline | None = None,
) -> tuple[ProjectMeasure, DCFResult | None, str | None]:
    project = entry.dcf_project
    if project is None:
        raise ValueError(f"Case {name!r} requires a DCF project.")
    streams, ledger = _project_receipts(entry, project, ledger, timeline=timeline)
    quote = repriced = unavailable = None
    if capacity_request is not None:
        try:
            if timeline is None:
                quote, repriced = _selected_capacity(
                    project, ledger, streams, capacity_request
                )
            else:
                quote, repriced = _dated_capacity_quote(
                    entry, project, ledger, streams, capacity_request, timeline
                )
        except _QuoteUnavailable as exc:
            if not allow_unavailable_quote:
                raise
            unavailable = exc.reason
        except _MissingReceiptForecast:
            if not allow_unavailable_quote:
                raise
            unavailable = "capacity_retained_forecast_missing"
    base = None
    if capacity_request is None or not any(
        stream.missing_price_years for stream in streams.values()
    ):
        base = _value_receipt_streams(entry, project, ledger, streams, timeline)
    shared = entry.shared_annual_costs
    price_base_year = (
        entry.annual_receipts.get("price_base_year")
        if entry.annual_receipts is not None
        else shared.dcf_real_price_base_year
        if shared
        else None
    )
    value = ProjectMeasure(
        name,
        "capacity-break-even" if capacity_request is not None else "project-npv",
        project.currency,
        project.cash_flow_basis,
        price_base_year,
        calendar_year(project.base_year),
        project.discount_rate,
        project.discount_rate_basis,
        _dcf_hurdle_source(entry),
        base,
        _describe_receipts(streams),
        quote,
        repriced=repriced if timeline is not None else None,
    )
    return value, repriced, unavailable

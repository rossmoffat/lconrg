"""Headless single-project valuation and capacity replacement."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pandas as pd

from ._pricing import resolve_pricing
from ._receipts import _constant_forecast, _ReceiptStream, _total_receipts
from .case import Case
from .dcf import (
    DCFProject,
    DCFResult,
    _calculate_dcf,
    _capacity_weight,
    _prepare_capacity_valuation,
    _price_capacity,
    _validate_repriced_npv,
)
from .fx import _finite
from .portfolio import (
    PortfolioEntry,
    _dcf_hurdle_source,
    _named_receipts,
    load_portfolio,
)
from .scenario import calendar_year
from .shared_costs import SharedAnnualCosts, _resolve_shared_costs


@dataclass(frozen=True, slots=True)
class CapacityQuote:
    """Replacement in project currency per billed kW-year for the selected basis."""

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
class ProjectMeasure:
    """One annual project valuation and an optional full replacement quote."""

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

    @property
    def npv(self) -> float | None:
        """Return the base NPV when all forecast receipts were supplied."""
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


def _shared_ledger(entry: PortfolioEntry) -> pd.DataFrame | None:
    shared = entry.shared_annual_costs
    if shared is None:
        return None
    case = entry.case
    project = entry.dcf_project
    if (
        not isinstance(shared, SharedAnnualCosts)
        or not isinstance(case, Case)
        or project is None
    ):
        raise ValueError("Shared annual costs require a plant case and DCF project.")
    pricing = resolve_pricing(case.plant, case.financial)
    _, ledger = _resolve_shared_costs(case, project, shared, pricing)
    return ledger


def _contract(
    streams: dict[str, _ReceiptStream], target: str | None
) -> tuple[str, _ReceiptStream]:
    capacity = {
        key: stream for key, stream in streams.items() if stream.kind == "capacity"
    }
    if target is None:
        if len(capacity) != 1:
            raise ValueError("Select one named capacity stream explicitly.")
        target = next(iter(capacity))
    if target not in capacity:
        raise ValueError(f"Unknown capacity stream {target!r}.")
    return target, capacity[target]


def _window(
    stream: _ReceiptStream, start_year: int | None, term_years: int | None
) -> dict[int, float]:
    if type(start_year) is not int or type(term_years) is not int or term_years <= 0:
        raise ValueError("Provide an integer start year and positive term in years.")
    if start_year < 1 or start_year + term_years - 1 > 9999:
        raise ValueError("Capacity window is outside calendar years 1 to 9999.")
    years = range(start_year, start_year + term_years)
    if set(years) - stream.billed_kw.keys():
        raise ValueError(
            "Capacity window requires a billed kW value for every payment year."
        )
    return {year: stream.billed_kw[year] for year in years}


def _describe_receipts(streams: dict[str, _ReceiptStream]) -> dict[str, dict]:
    descriptions = {}
    for name, stream in streams.items():
        description: dict[str, object] = {
            "kind": stream.kind,
            "source": stream.source,
            "cash": {
                str(year): stream.cash.get(year)
                for year in sorted(stream.cash.keys() | stream.missing_price_years)
            },
        }
        if stream.kind == "capacity":
            description["billed_kw"] = {
                str(year): kw for year, kw in sorted(stream.billed_kw.items())
            }
        if stream.index is not None:
            description["indexation"] = {
                "name": stream.index.name,
                "reference_year": stream.index.reference_year,
                "multipliers": {
                    str(year): factor
                    for year, factor in sorted(stream.index.multipliers.items())
                },
            }
        descriptions[name] = description
    return descriptions


def _quote_capacity(
    project: DCFProject,
    ledger: pd.DataFrame | None,
    streams: dict[str, _ReceiptStream],
    target: str,
    capacity: dict[int, float],
    quote_basis: str,
) -> CapacityQuote:
    selected = streams[target]
    index = selected.index if quote_basis == "indexed" else None
    if quote_basis == "indexed" and index is None:
        raise ValueError(
            "Indexed capacity quotes require indexation for the target stream."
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
    return CapacityQuote(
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
    """Value one annual project or quote a flat or indexed capacity replacement.

    Select a case for manifests with several members. Capacity replacement
    excludes the target forecast for the requested payment years and keeps
    all other cash. An unspecified in-window forecast leaves base NPV absent.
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
    name, entry = _member(portfolio, case)
    project = entry.dcf_project
    if project is None:
        raise ValueError(f"Case {name!r} requires a DCF project.")
    ledger = _shared_ledger(entry)
    streams = _named_receipts(entry, project, ledger)
    quote = None
    if measure == "capacity-break-even":
        target, selected = _contract(streams, target)
        capacity = _window(selected, start_year, term_years)
        quote = _quote_capacity(
            project, ledger, streams, target, capacity, quote_basis or "flat"
        )
    base = None
    if quote is None or not any(
        stream.missing_price_years for stream in streams.values()
    ):
        base_project = (
            replace(project, revenue=_total_receipts(streams)) if streams else project
        )
        base = _calculate_dcf(base_project, ledger)
    shared = entry.shared_annual_costs
    price_base_year = (
        entry.annual_receipts.get("price_base_year")
        if entry.annual_receipts is not None
        else shared.dcf_real_price_base_year
        if shared
        else None
    )
    return ProjectMeasure(
        name,
        measure,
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
    )

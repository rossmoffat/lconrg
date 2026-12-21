"""Resolve monetary inputs, reporting conventions and effective hurdles."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from numbers import Integral
from types import MappingProxyType

import numpy as np
import pandas as pd

from .dated import (
    Timeline,
    _cpi_source,
    build_timeline,
    date_month,
    month,
    month_text,
)
from .scenario import (
    _LEDGER_MONETARY_INPUTS,
    MAX_YEAR,
    MIN_YEAR,
    MONETARY_INPUTS,
    PRICE_FIELDS,
    FinancialAssumptions,
    MarketPriceBasis,
    PlantSpec,
    PricingMetadata,
    Scenario,
    _ImportedMarketPrice,
)


@dataclass(frozen=True)
class ResolvedCostPrice:
    """Effective source period for one monetary input."""

    basis: str
    base_year: int | None
    base_month: int | None


@dataclass(frozen=True)
class ResolvedPricing:
    """Validated conventions shared by the ledger, metadata and tariffs."""

    financial: FinancialAssumptions
    timeline: Timeline | None
    rate_source: str
    costs: Mapping[str, ResolvedCostPrice]
    market_inputs: Mapping[str, _ImportedMarketPrice]

    def active(self, ledger: pd.DataFrame) -> dict[str, ResolvedCostPrice]:
        """Validate real bases only for nonzero costs present in this ledger."""
        active = {}
        for column, name in _LEDGER_MONETARY_INPUTS.items():
            if column not in ledger:
                continue
            cost = self.costs[name]
            if (
                cost.basis == "real"
                and cost.base_year is None
                and ledger[column].ne(0).any()
            ):
                raise ValueError(f"Set a price base year for real input {name}.")
            active[name] = cost
        return active


def _price_basis_overrides(financial: FinancialAssumptions) -> dict[str, str]:
    bases = {"nominal", "real"}
    overrides = dict(financial.price_basis_overrides)
    legacy_basis = overrides.pop("variable_opex_gbp_per_hour", None)
    if legacy_basis is not None:
        overrides.setdefault("variable_opex_gbp_per_mwh", legacy_basis)
    if financial.price_basis not in bases or financial.discount_rate_basis not in bases:
        raise ValueError("Price and discount rate bases must be real or nominal.")
    if set(overrides) - set(MONETARY_INPUTS.values()) or any(
        basis not in bases for basis in overrides.values()
    ):
        raise ValueError(
            "Price basis overrides must map monetary input names to real or nominal."
        )
    return overrides


_PLANT_PRICES = set(MONETARY_INPUTS.values()) - set(PRICE_FIELDS)
_LEGACY_VARIABLE = "variable_opex_gbp_per_hour"


def _price_year(value: object, label: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer year.")
    year = int(value)
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise ValueError(f"{label} must be between {MIN_YEAR} and {MAX_YEAR}.")
    return year


def _plant_override(name: str, values: Mapping) -> dict:
    allowed = _PLANT_PRICES | {_LEGACY_VARIABLE}
    if not isinstance(values, Mapping) or values.keys() - allowed:
        raise ValueError(f"plant.{name} must map plant cost inputs only.")
    resolved = dict(values)
    if _LEGACY_VARIABLE in resolved:
        resolved.setdefault("variable_opex_gbp_per_mwh", resolved.pop(_LEGACY_VARIABLE))
    return resolved


def _effective_rate(
    plant: PlantSpec, financial: FinancialAssumptions
) -> FinancialAssumptions:
    if type(financial.use_common_discount_rate) is not bool:
        raise ValueError("use_common_discount_rate must be true or false.")
    if plant.discount_rate is None and plant.discount_rate_basis is None:
        return financial
    if plant.discount_rate is None or plant.discount_rate_basis not in (
        "real",
        "nominal",
    ):
        raise ValueError("Supply plant.discount_rate and its real or nominal basis.")
    if financial.use_common_discount_rate:
        return financial
    return replace(
        financial,
        discount_rate=plant.discount_rate,
        discount_rate_basis=plant.discount_rate_basis,
    )


def _dated_finance(
    plant: PlantSpec, finance: FinancialAssumptions
) -> tuple[FinancialAssumptions, Timeline | None]:
    uses_dates = (
        plant.price_base_date
        or plant.price_base_date_overrides
        or finance.price_base_date_overrides
    )
    if finance.dated is None:
        if uses_dates:
            raise ValueError("Set financial.dated to use YYYY-MM price bases.")
        return finance, None
    if finance.inflation_rate is not None:
        raise ValueError("Use dated.inflation_forecast instead of inflation_rate.")
    timeline = build_timeline(finance.dated, finance.base_year)
    report_year = timeline.reporting_month // 12
    if finance.reporting_price_base_year not in (None, report_year):
        raise ValueError(
            "reporting_price_base_year conflicts with the reporting price date."
        )
    dates = dict(finance.price_base_date_overrides)
    if dates.keys() - set(MONETARY_INPUTS.values()):
        raise ValueError("financial.price_base_date_overrides has unknown cost inputs.")
    year_overrides = _plant_override(
        "price_base_year_overrides", plant.price_base_year_overrides
    )
    for name in _PLANT_PRICES:
        # Suppress a default month when the more specific year applies, so
        # the cost resolves to December of that year instead.
        if name in year_overrides or (
            plant.price_base_date is None and plant.price_base_year is not None
        ):
            dates.pop(name, None)
        elif plant.price_base_date is not None:
            dates[name] = plant.price_base_date
    dates.update(
        _plant_override("price_base_date_overrides", plant.price_base_date_overrides)
    )
    for value in dates.values():
        month(value)
    return replace(
        finance, reporting_price_base_year=report_year, price_base_date_overrides=dates
    ), timeline


def _source_finance(
    plant: PlantSpec, finance: FinancialAssumptions
) -> FinancialAssumptions:
    changes_prices = (
        plant.price_basis is not None
        or plant.price_base_year is not None
        or plant.price_basis_overrides
        or plant.price_base_year_overrides
        or finance.price_base_year_overrides
    )
    if finance.reporting_price_base_year is None:
        if changes_prices:
            raise ValueError("Set financial.reporting_price_base_year for input bases.")
        return finance
    _price_year(
        finance.reporting_price_base_year, "financial.reporting_price_base_year"
    )
    bases = _price_basis_overrides(finance)
    years = dict(finance.price_base_year_overrides)
    if years.keys() - set(MONETARY_INPUTS.values()):
        raise ValueError("financial.price_base_year_overrides has unknown cost inputs.")
    if plant.price_basis is not None:
        bases.update(dict.fromkeys(_PLANT_PRICES, plant.price_basis))
    if plant.price_base_year is not None:
        years.update(dict.fromkeys(_PLANT_PRICES, plant.price_base_year))
    bases.update(_plant_override("price_basis_overrides", plant.price_basis_overrides))
    years.update(
        _plant_override("price_base_year_overrides", plant.price_base_year_overrides)
    )
    for name, year in years.items():
        _price_year(year, f"{name} price base year")
    if finance.price_base_year is not None:
        _price_year(finance.price_base_year, "financial.price_base_year")
    updated = replace(
        finance, price_basis_overrides=bases, price_base_year_overrides=years
    )
    _price_basis_overrides(updated)
    return updated


def resolve_pricing(
    plant: PlantSpec,
    financial: FinancialAssumptions,
    *,
    scenario: Scenario,
) -> ResolvedPricing:
    """Select effective periods once, before ledger-dependent validation."""
    selected, timeline = _dated_finance(plant, _effective_rate(plant, financial))
    finance = _source_finance(plant, selected)
    source = (
        "plant"
        if plant.discount_rate is not None and not finance.use_common_discount_rate
        else "portfolio"
    )
    costs = {}
    if finance.reporting_price_base_year is not None:
        for name in _LEDGER_MONETARY_INPUTS.values():
            basis = finance.price_basis_overrides.get(name, finance.price_basis)
            year = finance.price_base_year_overrides.get(name, finance.price_base_year)
            explicit = finance.price_base_date_overrides.get(name)
            base = None
            if basis != "real":
                year = None
            elif explicit is not None:
                base = month(explicit)
                year = base // 12
            elif timeline is not None and year is not None:
                base = 12 * year + 11
            costs[name] = ResolvedCostPrice(basis, year, base)
    market_inputs = {
        name: record
        for name in PRICE_FIELDS
        if isinstance(record := getattr(scenario, name), _ImportedMarketPrice)
    }
    return ResolvedPricing(
        finance, timeline, source, MappingProxyType(costs), market_inputs
    )


def _price_factors(
    ledger: pd.DataFrame, inflation: float, price_year: int
) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore"):
        escalation = np.power(1 + inflation, ledger.index.to_numpy() - price_year)
    if not (np.isfinite(escalation) & (escalation > 0)).all():
        raise ValueError("The inflation rate and years produce invalid price factors.")
    return escalation


def _market_price_bases(
    pricing: ResolvedPricing, ledger: pd.DataFrame, costs: dict[str, ResolvedCostPrice]
) -> dict[str, MarketPriceBasis]:
    finance = pricing.financial
    timeline = pricing.timeline
    cutoff = anchor = None
    if timeline is not None and timeline.indexed:
        actuals = timeline.actuals if isinstance(timeline.actuals, Mapping) else {}
        cutoff = max((month(key) for key in actuals.get("months", {})), default=None)
        if cutoff is None:
            # Same requested range as the ledger's dated CPI calculation.
            anchor = min(
                date_month(timeline.valuation),
                timeline.reporting_month,
                date_month(date.fromordinal(int(ledger.payment_date_ordinal.min()))),
                *(
                    cost.base_month
                    for cost in costs.values()
                    if cost.base_month is not None
                ),
            )
    explanations = {}
    for column, name in _LEDGER_MONETARY_INPUTS.items():
        if name not in PRICE_FIELDS:
            continue
        market = pricing.market_inputs.get(name)
        if market is None and not ledger[column].ne(0).any():
            continue
        cost = costs.get(name)
        if cost is None:
            basis = finance.price_basis_overrides.get(name, finance.price_basis)
            year = finance.price_base_year if basis == "real" else None
            cost = ResolvedCostPrice(basis, year, None)
        explicit_month = name in finance.price_base_date_overrides
        supplied_year = finance.price_base_year_overrides.get(name)
        reason = _market_basis_reason(
            cost, explicit_month, market is not None or supplied_year is not None
        )
        price_month = (
            month_text(cost.base_month) if cost.base_month is not None else None
        )
        precedence = (
            market.year_precedence
            if market is not None and market.price_base_date == price_month
            else None
        )
        ignored_years = precedence.ignored_years if precedence is not None else ()
        if (
            market is None
            and reason == "explicit_month"
            and supplied_year is not None
            and supplied_year != cost.base_year
        ):
            ignored_years = (supplied_year,)
        cpi_source = (
            _cpi_source(cost.base_month, cutoff, anchor)
            if cost.base_month is not None and timeline is not None and timeline.indexed
            else None
        )
        explanations[name] = MarketPriceBasis(
            source="market_csv" if market is not None else "inline",
            basis=cost.basis,
            price_base_year=cost.base_year,
            price_base_month=price_month,
            reason=reason,
            ignored_legacy_years=ignored_years,
            ignored_invalid_legacy_year=(
                precedence is not None and precedence.ignored_invalid_year
            ),
            base_cpi_source=cpi_source,
        )
    return explanations


def _market_basis_reason(
    cost: ResolvedCostPrice, explicit_month: bool, explicit_year: bool
) -> str:
    if cost.basis == "nominal":
        return "nominal_no_uplift"
    if explicit_month:
        return "explicit_month"
    if cost.base_year is None:
        return "as_entered"
    if not explicit_year:
        return "inherited_default"
    return "year_to_december" if cost.base_month is not None else "explicit_year"


def _pricing_metadata(
    pricing: ResolvedPricing, ledger: pd.DataFrame, costs: dict[str, ResolvedCostPrice]
) -> PricingMetadata | None:
    finance = pricing.financial
    if finance.reporting_price_base_year is None:
        return None
    bases = {name: c.basis for name, c in costs.items()}
    years = {name: c.base_year for name, c in costs.items()}
    if pricing.timeline is not None:
        return _dated_metadata(
            pricing, costs, bases, years, finance.reporting_price_base_year
        )
    nominal = finance.inflation_rate is not None
    return PricingMetadata(
        valuation_year=finance.base_year,
        reporting_price_base_year=finance.reporting_price_base_year,
        tariff_basis="flat nominal" if nominal else "inflation-linked",
        applied_discount_rate=(
            float(ledger.nominal_discount_rate.iloc[0])
            if nominal
            else finance.discount_rate
        ),
        discount_rate_basis="nominal" if nominal else "real",
        discount_rate_source=pricing.rate_source,
        input_price_bases=bases,
        input_price_base_years=years,
    )


def _dated_metadata(
    pricing: ResolvedPricing,
    costs: dict[str, ResolvedCostPrice],
    bases: dict[str, str],
    years: dict[str, int | None],
    report_year: int,
) -> PricingMetadata:
    finance = pricing.financial
    timeline = pricing.timeline
    assert timeline is not None  # noqa: S101
    dates = {name: c.base_month for name, c in costs.items()}
    actuals = timeline.actuals if isinstance(timeline.actuals, Mapping) else {}
    return PricingMetadata(
        finance.base_year,
        report_year,
        "flat nominal" if timeline.indexed else "inflation-linked",
        finance.discount_rate,
        finance.discount_rate_basis,
        pricing.rate_source,
        bases,
        years,
        timeline.valuation.isoformat(),
        month_text(timeline.reporting_month),
        timeline.year_end,
        {
            name: month_text(value) if value is not None else None
            for name, value in dates.items()
        },
        actuals.get("vintage"),
        max(actuals.get("months", {}), default=None),
        timeline.forecast,
    )

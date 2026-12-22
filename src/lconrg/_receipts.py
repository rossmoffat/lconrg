"""Resolve named annual project receipts on the declared DCF basis."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from fractions import Fraction
from math import fsum, isclose
from typing import cast

import pandas as pd

from ._ledger import _first_operating_fraction
from .dated import Timeline, exact_date, financial_period
from .dcf import DCFProject
from .fx import _finite
from .revenue_inputs import _MARKET_PROFIT, RevenueSchedule, _normalize_receipt


@dataclass(frozen=True)
class _CapacityIndex:
    name: str
    reference_year: int
    multipliers: dict[int, float]


@dataclass(frozen=True)
class _ReceiptStream:
    kind: str
    source: str
    cash: dict[int, float]
    billed_kw: dict[int, float]
    missing_price_years: frozenset[int]
    index: _CapacityIndex | None = None
    indexed_price: float | None = None
    price_source: dict | None = None
    market_profit: dict | None = None
    uses_plant_capacity: bool = False
    settlement_dates: dict[int, date] = field(default_factory=dict)


def _object(value: object, label: str, allowed: set[str] | None = None) -> Mapping:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object with string keys.")
    if allowed is not None and (extra := value.keys() - allowed):
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(extra))}.")
    return value


def _year(key: object, label: str) -> int:
    if isinstance(key, str) and key.isascii() and key.isdecimal():
        key = int(key)
    if type(key) is not int or not 1 <= key <= 9999:
        raise ValueError(f"{label} requires integer calendar years from 1 to 9999.")
    return key


def _schedule(value: object, label: str) -> dict[int, float]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{label} requires a nonempty annual schedule.")
    result: dict[int, float] = {}
    for key, amount in value.items():
        year = _year(key, label)
        if year in result:
            raise ValueError(f"{label} has duplicate year {year}.")
        result[year] = _finite(amount, f"{label} in {year}")
    return result


def _annual_prices(
    value: object, years: set[int], label: str, *, partial: bool
) -> dict[int, float]:
    if not isinstance(value, Mapping):
        return dict.fromkeys(years, _finite(cast(float, value), label))
    prices = _schedule(value, label) if value or partial else {}
    missing = sorted(years - prices.keys()) if not partial else []
    extra = sorted(prices.keys() - years)
    if missing or extra:
        raise ValueError(
            f"{label} must match the supported payment years "
            f"(missing: {missing}, extra: {extra})."
        )
    return prices


def _cash_product(volume: float, price: float, year: int) -> float:
    cash = _finite(volume * price, f"Receipt in {year}")
    if cash == 0 and volume != 0 and price != 0:
        raise ValueError(f"Receipt in {year} is outside the supported numeric range.")
    return cash


def _capacity_profile(value: object, years: set[int], label: str) -> dict[int, float]:
    if not isinstance(value, Mapping):
        return dict.fromkeys(years, _finite(cast(float, value), label))
    amounts = _schedule(value, label)
    if amounts.keys() != years:
        missing = sorted(years - amounts.keys())
        extra = sorted(amounts.keys() - years)
        raise ValueError(
            f"{label} must cover the paid_year_fraction years "
            f"(missing: {missing}, extra: {extra})."
        )
    return amounts


def _calculated_billed_kw(stream: Mapping, plant_mw: float | None) -> dict[int, float]:
    paid = _schedule(stream.get("paid_year_fraction"), "paid_year_fraction")
    years = set(paid)
    capacity = stream.get("contracted_mw")
    if isinstance(capacity, str) and capacity == "plant":
        if plant_mw is None:
            raise ValueError("contracted_mw='plant' requires a plant case.")
        capacity = plant_mw
    contracted = _capacity_profile(capacity, years, "contracted_mw")
    eligibility = _capacity_profile(
        stream.get("eligibility_factor"), years, "eligibility_factor"
    )
    billed = {}
    for year, fraction in paid.items():
        mw, eligible = contracted[year], eligibility[year]
        if mw < 0:
            raise ValueError(f"contracted_mw must be nonnegative in {year}.")
        if not 0 <= eligible <= 1:
            raise ValueError(f"eligibility_factor must be between 0 and 1 in {year}.")
        if not 0 <= fraction <= 1:
            raise ValueError(f"paid_year_fraction must be between 0 and 1 in {year}.")
        # Round the combined product once, even if a partial product is subnormal.
        try:
            kw = float(Fraction(mw) * 1_000 * Fraction(eligible) * Fraction(fraction))
        except OverflowError as exc:
            raise ValueError(f"Billed capacity kW in {year} must be finite.") from exc
        if kw == 0 and mw > 0 and eligible > 0 and fraction > 0:
            raise ValueError(
                f"Billed capacity kW in {year} is outside the supported numeric range."
            )
        billed[year] = kw
    return billed


def _capacity(
    stream: Mapping,
    source: str,
    plant_mw: float | None,
    schedule: RevenueSchedule | None = None,
    operating_years: set[int] | None = None,
) -> _ReceiptStream:
    calculated_fields = {"contracted_mw", "eligibility_factor", "paid_year_fraction"}
    _object(
        stream,
        "capacity stream",
        calculated_fields
        | {
            "kind",
            "source",
            "billed_kw",
            "price_per_kw_year",
            "indexation",
            "indexed_price_per_kw_year",
            "settlement_dates",
        },
    )
    if "billed_kw" in stream:
        if calculated_fields & stream.keys():
            raise ValueError("Choose either billed_kw or calculated capacity inputs.")
        volume = _schedule(stream["billed_kw"], "Billed capacity kW")
        if min(volume.values()) < 0:
            raise ValueError("Billed capacity kW must be nonnegative.")
    elif schedule and schedule.unit == "cash" and not calculated_fields & stream.keys():
        volume = {}
    else:
        if missing_fields := calculated_fields - stream.keys():
            raise ValueError(
                f"Calculated capacity requires {', '.join(sorted(missing_fields))}."
            )
        volume = _calculated_billed_kw(stream, plant_mw)
    years = set(volume)
    index = (
        _capacity_index(stream["indexation"], years) if "indexation" in stream else None
    )
    if schedule is not None:
        paid = {year for year, kw in volume.items() if kw > 0}
        if schedule.unit == "cash":
            required = paid if volume else None
            cash = _revenue_values(
                schedule, required, scalar_years=paid if volume else operating_years
            )
            return _ReceiptStream("capacity", source, cash, volume, frozenset(), index)
        prices = _revenue_values(
            schedule, paid, scalar_years=set(volume), allowed=set(volume)
        )
        reference_price = None
    else:
        prices, reference_price = _capacity_prices(stream, index, volume)
    missing = frozenset(
        year for year, kw in volume.items() if kw > 0 and year not in prices
    )
    cash = {
        year: _cash_product(kw, prices.get(year, 0.0), year)
        for year, kw in volume.items()
        if year not in missing
    }
    return _ReceiptStream(
        "capacity", source, cash, volume, missing, index, reference_price
    )


def _capacity_index(raw: object, years: set[int]) -> _CapacityIndex:
    index = _object(
        raw, "capacity indexation", {"name", "reference_year", "multipliers"}
    )
    name = index.get("name")
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError(
            "Capacity indexation requires a nonblank name with printable text."
        )
    reference_year = index.get("reference_year")
    if type(reference_year) is not int or not 1 <= reference_year <= 9999:
        raise ValueError(
            "Capacity indexation requires an integer reference_year from 1 to 9999."
        )
    multipliers = _schedule(index.get("multipliers"), "Index multipliers")
    if multipliers.keys() != years:
        raise ValueError(
            "Index multipliers must cover exactly the capacity forecast years "
            f"(missing: {sorted(years - multipliers.keys())}, "
            f"extra: {sorted(multipliers.keys() - years)})."
        )
    if min(multipliers.values()) <= 0:
        raise ValueError("Index multipliers must be positive.")
    return _CapacityIndex(name, reference_year, multipliers)


def _capacity_prices(
    stream: Mapping, index: _CapacityIndex | None, volume: dict[int, float]
) -> tuple[dict[int, float], float | None]:
    if "indexed_price_per_kw_year" in stream:
        if index is None or "price_per_kw_year" in stream:
            raise ValueError(
                "indexed_price_per_kw_year requires indexation "
                "and excludes price_per_kw_year."
            )
        price = _finite(stream["indexed_price_per_kw_year"], "Indexed capacity price")
        return {
            year: _cash_product(multiplier, price, year)
            for year, multiplier in index.multipliers.items()
            if volume[year] > 0
        }, price
    if "price_per_kw_year" in stream:
        return _annual_prices(
            stream["price_per_kw_year"], set(volume), "price_per_kw_year", partial=True
        ), None
    return {}, None


def _stream(
    raw: object, generation: pd.Series | None, plant_mw: float | None
) -> _ReceiptStream:
    stream = _object(raw, "receipt stream")
    kind, source = stream.get("kind"), stream.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("A receipt stream requires a nonblank source.")
    if kind == _MARKET_PROFIT:
        raise ValueError("Market profit requires a market_profit revenue schedule.")
    if kind == "capacity":
        return _capacity(stream, source, plant_mw)
    if kind == "energy" and "achieved_price_per_mwh" in stream:
        _object(stream, "energy stream", {"kind", "source", "achieved_price_per_mwh"})
        if generation is None:
            raise ValueError(
                "Achieved energy prices require shared annual plant costs."
            )
        prices = _annual_prices(
            stream["achieved_price_per_mwh"],
            set(generation.index),
            "achieved_price_per_mwh",
            partial=False,
        )
        cash = {
            year: _cash_product(generation[year], price, year)
            for year, price in prices.items()
        }
    elif kind in ("energy", "ancillary", "other"):
        _object(stream, f"{kind} stream", {"kind", "source", "cash"})
        cash = _schedule(stream.get("cash"), "Receipt cash")
    else:
        raise ValueError("Receipt kind must be energy, capacity, ancillary or other.")
    return _ReceiptStream(kind, source, cash, {}, frozenset())


def _revenue_values(
    schedule: RevenueSchedule,
    required: set[int] | None,
    *,
    scalar_years: set[int] | None,
    allowed: set[int] | None = None,
) -> dict[int, float]:
    values = schedule.values
    if not isinstance(values, Mapping):
        if not scalar_years:
            raise ValueError("A scalar revenue schedule requires eligible years.")
        return dict.fromkeys(
            sorted(scalar_years), _finite(cast(float, values), schedule.stream)
        )
    missing = sorted((required or set()) - values.keys())
    extra = sorted(values.keys() - allowed) if allowed is not None else []
    if missing or extra:
        raise ValueError(
            f"Revenue coverage has missing years {missing} and extra years {extra}."
        )
    return dict(values)


def _market_profit(
    schedule: RevenueSchedule,
    stream: Mapping,
    generation: pd.Series | None,
    plant_mw: float | None,
    timeline: Timeline | None,
) -> _ReceiptStream:
    _object(stream, "market profit stream", {"kind", "source"})
    if generation is None or plant_mw is None or generation.empty:
        raise ValueError("Market profit requires shared plant costs and generation.")
    years = set(generation.index)
    values = _revenue_values(schedule, years, scalar_years=years, allowed=years)
    fractions = dict.fromkeys(sorted(years), 1.0)
    first_year = min(years)
    fractions[first_year] = _first_operating_fraction(first_year, timeline)
    quantities = None
    if schedule.unit == "per_mwh":
        quantities = generation.to_dict()
    elif schedule.unit == "per_installed_mw_year":
        quantities = {
            year: _cash_product(plant_mw, fraction, year)
            for year, fraction in fractions.items()
        }
    cash = (
        values
        if quantities is None
        else {
            year: _cash_product(quantities[year], value, year)
            for year, value in values.items()
        }
    )
    audit = {
        "scope": "all_modelled_merchant_energy",
        "operating_year_fraction": {
            str(year): fraction for year, fraction in fractions.items()
        },
        "net_mwh": {str(year): float(mwh) for year, mwh in generation.items()},
        "installed_mw": float(plant_mw),
        "billing_quantity": (
            None
            if quantities is None
            else {str(year): float(quantity) for year, quantity in quantities.items()}
        ),
    }
    return _ReceiptStream(
        _MARKET_PROFIT, schedule.source, cash, {}, frozenset(), market_profit=audit
    )


def _source_stream(
    schedule: RevenueSchedule,
    stream: Mapping,
    generation: pd.Series | None,
    plant_mw: float | None,
    operating_years: set[int] | None,
    timeline: Timeline | None,
) -> _ReceiptStream:
    if "source" in stream and (
        not isinstance(stream["source"], str) or not stream["source"].strip()
    ):
        raise ValueError("A receipt stream requires a nonblank source.")
    stream = {**stream, "source": schedule.source}
    kind = stream.get("kind")
    if kind == _MARKET_PROFIT:
        return _market_profit(schedule, stream, generation, plant_mw, timeline)
    if kind == "capacity" and schedule.unit in ("cash", "per_kw_year"):
        return _capacity(stream, schedule.source, plant_mw, schedule, operating_years)
    if kind == "energy" and schedule.unit == "per_mwh":
        if generation is None:
            raise ValueError("Achieved energy prices require shared plant costs.")
        values = _revenue_values(
            schedule,
            operating_years,
            scalar_years=operating_years,
            allowed=operating_years,
        )
        return _stream(
            {**stream, "achieved_price_per_mwh": values}, generation, plant_mw
        )
    if kind in ("energy", "ancillary", "other") and schedule.unit == "cash":
        cash = _revenue_values(
            schedule,
            operating_years,
            scalar_years=operating_years,
            allowed=operating_years,
        )
        return _stream({**stream, "cash": cash}, generation, plant_mw)
    raise ValueError(
        f"Revenue unit {schedule.unit!r} is unsupported for kind {kind!r}."
    )


def _streams(
    raw: object,
    project: DCFProject,
    price_base_year: int | None,
    generation: pd.Series | None,
    *,
    plant_mw: float | None,
    operating_years: set[int] | None,
    schedules: tuple[RevenueSchedule, ...],
    inflation_rate: float | None,
    timeline: Timeline | None,
) -> dict[str, _ReceiptStream]:
    block = _object(
        raw,
        "annual_receipts",
        {"schema_version", "currency", "cash_flow_basis", "price_base_year", "streams"},
    )
    if type(block.get("schema_version")) is not int or block["schema_version"] != 1:
        raise ValueError("annual_receipts.schema_version must be 1.")
    if (
        not project.cash_flow_basis
        or block.get("cash_flow_basis") != project.cash_flow_basis
    ):
        raise ValueError("annual_receipts must match the declared DCF cash-flow basis.")
    if block.get("currency") != project.currency:
        raise ValueError("annual_receipts.currency must match dcf.currency.")
    _validate_price_year(block, project, price_base_year)
    configured = _object(block.get("streams"), "annual_receipts.streams")
    if not configured:
        raise ValueError("annual_receipts requires at least one named stream.")
    supplied = _bind_revenue_schedules(configured, schedules)
    streams = {}
    for key, raw_stream in configured.items():
        if (
            not key
            or not key.isprintable()
            or key != key.strip()
            or key.startswith(("=", "+", "-", "@"))
        ):
            raise ValueError(f"Invalid receipt stream identifier: {key!r}.")
        try:
            schedule = supplied.get(key)
            priced = (
                _source_stream(
                    schedule,
                    _object(raw_stream, "receipt stream"),
                    generation,
                    plant_mw,
                    operating_years,
                    timeline,
                )
                if schedule is not None
                else _stream(raw_stream, generation, plant_mw)
            )
            priced = _capacity_settlement_terms(raw_stream, priced, timeline)
            if schedule is not None:
                cash, audit = _normalize_receipt(
                    schedule,
                    priced.cash,
                    project,
                    block.get("price_base_year"),
                    inflation_rate,
                    timeline,
                    settlement_dates=priced.settlement_dates,
                )
                priced = replace(priced, cash=cash, price_source=audit)
            streams[key] = priced
        except ValueError as exc:
            raise ValueError(f"Stream {key!r}: {exc}") from exc
    if sum(stream.kind == "energy" for stream in streams.values()) > 1:
        raise ValueError("Supply one energy stream to allocate net generation once.")
    return streams


def _capacity_settlement_terms(
    raw: Mapping, stream: _ReceiptStream, timeline: Timeline | None
) -> _ReceiptStream:
    if raw.get("contracted_mw") == "plant":
        stream = replace(stream, uses_plant_capacity=True)
    if "settlement_dates" in raw:
        stream = replace(
            stream,
            settlement_dates=_settlement_dates(
                raw["settlement_dates"], stream, timeline
            ),
        )
    return stream


def _settlement_dates(
    raw: object, stream: _ReceiptStream, timeline: Timeline | None
) -> dict[int, date]:
    if timeline is None:
        raise ValueError("Capacity settlement_dates requires dated project DCF.")
    label = "settlement_dates"
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Capacity settlement_dates must map service years to dates.")
    dates = {}
    valid_years = (
        stream.billed_kw.keys() | stream.cash.keys() | stream.missing_price_years
    )
    for key, payment in raw.items():
        year = _year(key, label)
        if year in dates:
            raise ValueError(f"Capacity settlement_dates repeats service year {year}.")
        if year not in valid_years:
            raise ValueError(f"No capacity forecast or billed quantity for {year}.")
        dates[year] = exact_date(payment, f"Capacity settlement date for {year}")
    return dates


def _bind_revenue_schedules(
    configured: object,
    schedules: tuple[RevenueSchedule, ...],
) -> dict[str, RevenueSchedule]:
    definitions = _object(configured, "annual_receipts.streams")
    supplied: dict[str, RevenueSchedule] = {}
    for schedule in schedules:
        if not isinstance(schedule, RevenueSchedule):
            raise ValueError("Expected RevenueSchedule objects.")
        name = schedule.stream
        if name in supplied:
            raise ValueError(f"Duplicate revenue stream {name!r}.")
        if name not in definitions:
            raise ValueError(
                f"Revenue stream {name!r} requires a named stream definition."
            )
        stream = _object(definitions[name], f"receipt stream {name!r}")
        _validate_market_profit_kind(name, stream.get("kind"))
        if stream.keys() & {
            "cash",
            "achieved_price_per_mwh",
            "price_per_kw_year",
            "indexed_price_per_kw_year",
        }:
            raise ValueError(
                f"Revenue stream {name!r} appears in a schedule and inline."
            )
        supplied[name] = schedule
    if _MARKET_PROFIT in supplied and any(
        _object(stream, "receipt stream").get("kind") == "energy"
        for stream in definitions.values()
    ):
        raise ValueError("Market profit overlaps a gross energy receipt stream.")
    return supplied


def _validate_market_profit_kind(name: str, kind: object) -> None:
    if (name == _MARKET_PROFIT) != (kind == _MARKET_PROFIT):
        raise ValueError(
            "The market_profit revenue schedule requires kind 'market_profit'."
        )


def _net_market_costs(
    streams: dict[str, _ReceiptStream],
    ledger: pd.DataFrame | None,
) -> pd.DataFrame | None:
    profit = streams.get(_MARKET_PROFIT)
    if profit is None or profit.market_profit is None:
        return ledger
    if ledger is None:
        raise ValueError("Market profit requires shared DCF costs.")
    years = sorted(profit.cash)
    columns = ["fuel", "carbon_emissions"]
    excluded = ledger.loc[years, columns]
    dcf_costs = ledger.copy()
    dcf_costs.loc[years, columns] = 0.0
    streams[_MARKET_PROFIT] = replace(
        profit,
        market_profit={
            **profit.market_profit,
            "reason": "fuel_and_carbon_emissions_included_in_market_profit",
            "avoided_double_counting": {
                column: {
                    str(year): float(amount)
                    for year, amount in excluded[column].items()
                }
                for column in columns
            },
        },
    )
    return dcf_costs


def _validate_price_year(
    block: Mapping, project: DCFProject, price_base_year: int | None
) -> None:
    if project.cash_flow_basis == "nominal":
        if "price_base_year" in block:
            raise ValueError("Nominal annual_receipts must omit price_base_year.")
        return
    year = block.get("price_base_year")
    if type(year) is not int or not 1 <= year <= 9999:
        raise ValueError("Real annual_receipts requires an integer price_base_year.")
    if price_base_year is not None and price_base_year != year:
        raise ValueError("annual_receipts.price_base_year must match shared DCF costs.")


class _MissingReceiptForecast(ValueError):
    """A forecast price is required for one or more valued payment years."""


def _receipt_cash(
    streams: Mapping[str, _ReceiptStream],
    target: str | None = None,
    window: frozenset[int] = frozenset(),
) -> Iterator[tuple[int, date | None, float]]:
    for key, stream in streams.items():
        excluded = window if key == target else frozenset()
        if missing := stream.missing_price_years - excluded:
            raise _MissingReceiptForecast(
                f"Forecast prices are missing for retained stream {key!r}. "
                f"price_per_kw_year missing years: {sorted(missing)}."
            )
        for year, amount in stream.cash.items():
            if year not in excluded:
                yield year, stream.settlement_dates.get(year), amount


def _total_receipts(
    streams: Mapping[str, _ReceiptStream],
    target: str | None = None,
    window: frozenset[int] = frozenset(),
) -> dict[int, float]:
    cash: dict[int, list[float]] = {}
    for year, _, amount in _receipt_cash(streams, target, window):
        cash.setdefault(year, []).append(amount)
    try:
        return {year: fsum(amounts) for year, amounts in cash.items()}
    except OverflowError as exc:
        raise ValueError("Named receipts exceed the supported numeric range.") from exc


def _settled_receipts(
    streams: Mapping[str, _ReceiptStream], timeline: Timeline
) -> tuple[dict[int, float], dict[tuple[int, date], float]]:
    scheduled: dict[int, list[float]] = {}
    settled: dict[tuple[int, date], list[float]] = {}
    for year, payment, amount in _receipt_cash(streams):
        if payment is None or payment == financial_period(year, timeline.year_end).end:
            scheduled.setdefault(year, []).append(amount)
        else:
            settled.setdefault((year, payment), []).append(amount)
    try:
        return (
            {year: fsum(amounts) for year, amounts in scheduled.items()},
            {key: fsum(amounts) for key, amounts in settled.items()},
        )
    except OverflowError as exc:
        raise ValueError("Named receipts exceed the supported numeric range.") from exc


def _constant_forecast(
    stream: _ReceiptStream, capacity: Mapping[int, float]
) -> float | None:
    paid = [year for year, kw in capacity.items() if kw > 0]
    if not paid or not stream.cash.keys() >= set(paid):
        return None
    rate = stream.cash[paid[0]] / capacity[paid[0]]
    return (
        rate
        if all(
            isclose(stream.cash[year], rate * capacity[year], rel_tol=1e-14, abs_tol=0)
            for year in paid
        )
        else None
    )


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
        if stream.settlement_dates:
            description["settlement_dates"] = {
                str(year): payment.isoformat()
                for year, payment in sorted(stream.settlement_dates.items())
            }
        if stream.price_source is not None:
            description["price_source"] = stream.price_source
        if stream.market_profit is not None:
            description["market_profit"] = stream.market_profit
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

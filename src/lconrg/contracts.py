"""Allocate metered power and settle physical sales and financial differences."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import fsum, inf, nextafter
from typing import Literal

from .dated import _finite, _require_date, monthly_periods
from .metered import (
    MeteredInterval,
    MonthlyMeteredCash,
    _MeteredObservation,
    _month_start,
    _utc,
    _validated_observations,
)

_DifferenceRule = Literal[
    "two_way", "gb-ar6-intermittent-2024-03-13", "ie-ress3-rev1-2023-08"
]
_Component = Literal[
    "merchant_sale", "ppa_sale", "ppa_shortfall", "cfd_sale", "cfd_difference"
]
_RULE_CONTEXT = {
    "gb-ar6-intermittent-2024-03-13": ("GB", "GBP"),
    "ie-ress3-rev1-2023-08": ("IE", "EUR"),
}


@dataclass(frozen=True, slots=True)
class PowerPriceIndex:
    """Positive monthly levels and base level for a named price index."""

    source: str
    levels: Mapping[date, float]
    base_level: float
    lag_months: int = 0


@dataclass(frozen=True, slots=True)
class PowerContract:
    """A physical PPA or two-way CfD on a half-open UTC contract window.

    Supply exactly one volume rule. Fixed MWh applies per metered interval.
    A production share applies to the common eligible MWh before allocation.
    Rates use nominal major currency per MWh. Bounds apply after indexation.
    """

    contract_id: str
    kind: Literal["ppa", "cfd"]
    start_utc: datetime
    end_utc: datetime
    price_per_mwh: float
    source: str
    fixed_mwh: float | None = None
    production_share: float | None = None
    index: PowerPriceIndex | None = None
    floor_per_mwh: float | None = None
    cap_per_mwh: float | None = None
    negative_price_rule: Literal["none", "negative", "nonpositive"] = "none"
    shortfall_cost_per_mwh: float | None = None
    difference_rule: _DifferenceRule = "two_way"


@dataclass(frozen=True, slots=True)
class PowerContractInterval:
    """Supplied contract price observation and cash date for an active meter row.

    Set suspended only when a separate contract rule has resolved the period's
    treatment. For a PPA it releases physical volume. For a CfD it zeros the
    difference while the underlying generation is still sold.
    """

    contract_id: str
    start_utc: datetime
    payment_date: date
    reference_price_per_mwh: float | None = None
    suspended: bool = False
    effective_strike_per_mwh: float | None = None
    day_ahead_price_per_mwh: float | None = None
    dispatch_compliant: bool | None = None


@dataclass(frozen=True, slots=True)
class PowerAllocation:
    """Audit quantities and price assumptions for one active contract."""

    contract_id: str
    source: str
    requested_mwh: float
    allocated_mwh: float
    shortfall_mwh: float
    price_per_mwh: float
    reference_price_per_mwh: float | None
    index_month: date | None
    index_factor: float | None
    suspended: bool
    difference_rule: _DifferenceRule
    index_source: str | None
    day_ahead_price_per_mwh: float | None
    dispatch_compliant: bool | None


@dataclass(frozen=True, slots=True)
class PowerCashLine:
    """One signed sale, shortfall charge or CfD difference in nominal currency."""

    component: _Component
    contract_id: str | None
    quantity_mwh: float
    rate_per_mwh: float
    amount: float
    payment_date: date


@dataclass(frozen=True, slots=True)
class PowerIntervalSettlement:
    """Metered output, allocation and cash lines for one UTC meter interval."""

    start_utc: datetime
    end_utc: datetime
    accrual_date: date
    energy_mwh: float
    eligible_mwh: float
    merchant_mwh: float
    allocations: tuple[PowerAllocation, ...]
    lines: tuple[PowerCashLine, ...]


@dataclass(frozen=True, slots=True)
class PowerSettlement:
    """Auditable power settlement in one nominal currency."""

    calendar: Literal["GB", "IE"]
    currency: Literal["GBP", "EUR"]
    intervals: tuple[PowerIntervalSettlement, ...]
    months: tuple[MonthlyMeteredCash, ...]


def _check_index(index: PowerPriceIndex) -> None:
    if (
        not isinstance(index, PowerPriceIndex)
        or not isinstance(index.source, str)
        or not index.source.strip()
        or not isinstance(index.levels, Mapping)
        or not index.levels
    ):
        raise ValueError("Price index requires a source and monthly levels.")
    if type(index.lag_months) is not int or index.lag_months < 0:
        raise ValueError("Price index lag must be a nonnegative number of months.")
    if _finite(index.base_level, "Index base level") <= 0:
        raise ValueError("Index base level must be positive.")
    for month, value in index.levels.items():
        _require_date(month, "Index month")
        if month.day != 1 or _finite(value, "Index level") <= 0:
            raise ValueError("Index levels must be positive and keyed by month start.")


def _check_versioned_contract(
    contract: PowerContract, calendar: str, currency: str, interval_minutes: int
) -> None:
    if (
        not isinstance(contract.difference_rule, str)
        or _RULE_CONTEXT.get(contract.difference_rule) != (calendar, currency)
        or contract.kind != "cfd"
        or interval_minutes != 60
    ):
        raise ValueError(
            "Versioned difference rules require the applicable calendar, "
            "currency and hourly CfD."
        )
    if (
        contract.negative_price_rule != "none"
        or contract.index is not None
        or contract.floor_per_mwh is not None
        or contract.cap_per_mwh is not None
    ):
        raise ValueError(
            "Versioned difference rules require resolved strikes and "
            "their own negative-price treatment."
        )
    if contract.production_share != 1:
        raise ValueError(
            "Versioned rules use a production share of one on resolved eligible energy."
        )


def _check_volume_rule(contract: PowerContract) -> None:
    if (contract.fixed_mwh is None) == (contract.production_share is None):
        raise ValueError("Specify exactly one of fixed MWh and production share.")
    if contract.fixed_mwh is not None and _finite(contract.fixed_mwh, "Fixed MWh") <= 0:
        raise ValueError("Fixed MWh must be positive.")
    if (
        contract.production_share is not None
        and not 0 < _finite(contract.production_share, "Production share") <= 1
    ):
        raise ValueError("Production share must be greater than zero and at most one.")
    if contract.shortfall_cost_per_mwh is not None and (
        contract.kind != "ppa"
        or contract.fixed_mwh is None
        or _finite(contract.shortfall_cost_per_mwh, "Shortfall cost") < 0
    ):
        raise ValueError("A nonnegative shortfall cost applies only to fixed MWh PPAs.")


def _check_price_rule(contract: PowerContract) -> None:
    _finite(contract.price_per_mwh, "Contract price")
    for bound in (contract.floor_per_mwh, contract.cap_per_mwh):
        if bound is not None:
            _finite(bound, "Contract price bound")
    if (
        contract.floor_per_mwh is not None
        and contract.cap_per_mwh is not None
        and contract.floor_per_mwh > contract.cap_per_mwh
    ):
        raise ValueError("Contract price floor cannot exceed cap.")
    if contract.index is not None:
        _check_index(contract.index)


def _check_contract(
    contract: PowerContract, calendar: str, currency: str, interval_minutes: int
) -> tuple[datetime, datetime]:
    if not isinstance(contract, PowerContract):
        raise ValueError("Each contract must be a PowerContract.")
    if not isinstance(contract.contract_id, str) or not contract.contract_id.strip():
        raise ValueError("Contract ID must be nonempty.")
    if not isinstance(contract.source, str) or not contract.source.strip():
        raise ValueError("Contract source must be nonempty.")
    if contract.kind not in ("ppa", "cfd"):
        raise ValueError("Contract kind must be ppa or cfd.")
    if contract.negative_price_rule not in ("none", "negative", "nonpositive"):
        raise ValueError("Invalid negative price rule.")
    begin = _utc(contract.start_utc, "Contract start")
    end = _utc(contract.end_utc, "Contract end")
    if begin >= end:
        raise ValueError("Contract start must precede its exclusive end.")
    _check_volume_rule(contract)
    _check_price_rule(contract)
    if contract.difference_rule != "two_way":
        _check_versioned_contract(contract, calendar, currency, interval_minutes)
    return begin, end


def _effective_price(
    contract: PowerContract, accrual_date: date
) -> tuple[float, date | None, float]:
    index = contract.index
    month = None
    factor = 1.0
    if index is not None:
        year, month_index = divmod(
            accrual_date.year * 12 + accrual_date.month - 1 - index.lag_months, 12
        )
        if year < 1:
            raise ValueError("Price index lag precedes the supported calendar.")
        month = date(year, month_index + 1, 1)
        if month not in index.levels:
            raise ValueError(
                f"{contract.contract_id}: missing price index month {month}."
            )
        factor = _finite(
            float(index.levels[month]) / float(index.base_level), "Index factor"
        )
        if factor <= 0:
            raise ValueError("Price index factor is too small to represent.")
    price = _finite(float(contract.price_per_mwh) * factor, "Indexed contract price")
    if contract.floor_per_mwh is not None:
        price = max(price, float(contract.floor_per_mwh))
    if contract.cap_per_mwh is not None:
        price = min(price, float(contract.cap_per_mwh))
    return price, month, factor


def _price_suspends(contract: PowerContract, reference: float | None) -> bool:
    return reference is not None and (
        (contract.negative_price_rule == "negative" and reference < 0)
        or (contract.negative_price_rule == "nonpositive" and reference <= 0)
    )


def _scheme_treatment(
    contract: PowerContract,
    terms: PowerContractInterval,
    reference: float | None,
) -> tuple[float, bool, float | None]:
    if terms.suspended:
        raise ValueError(
            "Versioned difference rules determine which prices suspend settlement."
        )
    price = _finite(terms.effective_strike_per_mwh, "Resolved scheme strike")
    reference = _finite(reference, "Contract reference price")
    if contract.difference_rule == "ie-ress3-rev1-2023-08":
        day_ahead = _finite(terms.day_ahead_price_per_mwh, "Irish day-ahead price")
        if type(terms.dispatch_compliant) is not bool:
            raise ValueError("Irish dispatch compliance must be supplied as a boolean.")
        return (
            price,
            price > reference and (day_ahead < 0 or not terms.dispatch_compliant),
            day_ahead,
        )
    if (
        terms.day_ahead_price_per_mwh is not None
        or terms.dispatch_compliant is not None
    ):
        raise ValueError("Day-ahead and dispatch fields apply to the Irish rule.")
    return price, reference < 0, None


def _allocation(
    contract: PowerContract,
    terms: PowerContractInterval,
    row: _MeteredObservation,
    eligible: float,
) -> PowerAllocation:
    _payment_date(terms.payment_date, row.accrual_date)
    if type(terms.suspended) is not bool:
        raise ValueError("Suspended must be a boolean.")
    reference = terms.reference_price_per_mwh
    if reference is not None:
        reference = _finite(reference, "Contract reference price")
    elif contract.kind == "cfd" or contract.negative_price_rule != "none":
        raise ValueError(f"{contract.contract_id}: reference price is required.")
    day_ahead = None
    if contract.difference_rule == "two_way":
        if any(
            value is not None
            for value in (
                terms.effective_strike_per_mwh,
                terms.day_ahead_price_per_mwh,
                terms.dispatch_compliant,
            )
        ):
            raise ValueError(
                "Resolved strike and scheme-specific inputs require a versioned rule."
            )
        price, index_month, factor = _effective_price(contract, row.accrual_date)
        suspended = terms.suspended or _price_suspends(contract, reference)
    else:
        price, suspended, day_ahead = _scheme_treatment(contract, terms, reference)
        index_month, factor = None, None
    if suspended and contract.kind == "ppa":
        requested = allocated = 0.0
    elif contract.fixed_mwh is not None:
        requested = float(contract.fixed_mwh)
        allocated = min(requested, eligible)
    else:
        requested = allocated = eligible * float(contract.production_share or 0)
    return PowerAllocation(
        contract_id=contract.contract_id,
        source=contract.source,
        requested_mwh=requested,
        allocated_mwh=allocated,
        shortfall_mwh=requested - allocated,
        price_per_mwh=price,
        reference_price_per_mwh=reference,
        index_month=index_month,
        index_factor=factor,
        suspended=suspended,
        difference_rule=contract.difference_rule,
        index_source=contract.index.source if contract.index is not None else None,
        day_ahead_price_per_mwh=day_ahead,
        dispatch_compliant=terms.dispatch_compliant,
    )


def _payment_date(payment: date, accrual: date) -> None:
    _require_date(payment, "Payment date")
    if payment < accrual:
        raise ValueError("Payment date cannot precede the local accrual date.")


def _cash_line(
    component: _Component,
    contract_id: str | None,
    volume: float,
    rate: float,
    payment: date,
) -> PowerCashLine:
    return PowerCashLine(
        component,
        contract_id,
        volume,
        rate,
        _finite(volume * rate, f"{component} amount"),
        payment,
    )


def _contract_lines(
    contract: PowerContract,
    terms: PowerContractInterval,
    row: _MeteredObservation,
    allocation: PowerAllocation,
) -> tuple[PowerCashLine, ...]:
    volume = allocation.allocated_mwh
    if contract.kind == "ppa":
        sale = _cash_line(
            "ppa_sale",
            contract.contract_id,
            volume,
            allocation.price_per_mwh,
            terms.payment_date,
        )
        if contract.shortfall_cost_per_mwh is None:
            return (sale,)
        return (
            sale,
            _cash_line(
                "ppa_shortfall",
                contract.contract_id,
                allocation.shortfall_mwh,
                -float(contract.shortfall_cost_per_mwh),
                terms.payment_date,
            ),
        )
    reference = _finite(allocation.reference_price_per_mwh, "Contract reference price")
    difference = (
        0.0
        if allocation.suspended
        else _finite(allocation.price_per_mwh - reference, "CfD difference rate")
    )
    return (
        _cash_line(
            "cfd_sale",
            contract.contract_id,
            volume,
            row.price_per_mwh,
            row.payment_date,
        ),
        _cash_line(
            "cfd_difference",
            contract.contract_id,
            volume,
            difference,
            terms.payment_date,
        ),
    )


def _total(values: Iterable[float]) -> float:
    try:
        return _finite(fsum(values), "Settlement total")
    except OverflowError as exc:
        raise ValueError("Settlement total exceeds numeric range.") from exc


def _monthly_cash(
    rows: tuple[PowerIntervalSettlement, ...],
) -> tuple[MonthlyMeteredCash, ...]:
    energy: defaultdict[date, list[float]] = defaultdict(list)
    accrued: defaultdict[date, list[float]] = defaultdict(list)
    paid: defaultdict[date, list[float]] = defaultdict(list)
    for row in rows:
        month = _month_start(row.accrual_date)
        energy[month].append(row.energy_mwh)
        for line in row.lines:
            accrued[month].append(line.amount)
            paid[_month_start(line.payment_date)].append(line.amount)
    periods = monthly_periods(min(energy), max(max(energy), max(paid)))
    return tuple(
        MonthlyMeteredCash(
            period.start,
            _total(energy[period.start]),
            _total(accrued[period.start]),
            _total(paid[period.start]),
        )
        for period in periods
    )


_ContractWindow = tuple[PowerContract, datetime, datetime]
_ContractObservations = dict[tuple[str, datetime], PowerContractInterval]


def _contract_windows(
    contracts: Iterable[PowerContract],
    first: datetime,
    stop: datetime,
    calendar: str,
    currency: str,
    interval_minutes: int,
) -> tuple[_ContractWindow, ...]:
    duration = timedelta(minutes=interval_minutes)
    windows: dict[str, _ContractWindow] = {}
    for contract in contracts:
        begin, end = _check_contract(contract, calendar, currency, interval_minutes)
        if contract.contract_id in windows:
            raise ValueError(f"Duplicate contract ID {contract.contract_id!r}.")
        if any(
            first < edge < stop and (edge - first) % duration for edge in (begin, end)
        ):
            raise ValueError(
                f"{contract.contract_id}: contract window must align to the UTC "
                "meter grid."
            )
        windows[contract.contract_id] = contract, begin, end
    return tuple(windows.values())


def _contract_observations(
    observations: Iterable[PowerContractInterval],
) -> _ContractObservations:
    by_key: _ContractObservations = {}
    for terms in observations:
        if not isinstance(terms, PowerContractInterval) or not isinstance(
            terms.contract_id, str
        ):
            raise ValueError("Require a PowerContractInterval with a contract ID.")
        key = terms.contract_id, _utc(terms.start_utc, "Contract interval start")
        if key in by_key:
            raise ValueError(
                f"Duplicate contract observation for {key[0]} at {key[1]}."
            )
        by_key[key] = terms
    return by_key


def _take_eligible_energy(
    row: _MeteredObservation,
    schedule: dict[datetime, float] | None,
    divisor: int,
) -> float:
    if schedule is None:
        return row.energy_mwh
    if row.start_utc not in schedule:
        raise ValueError(f"Missing eligible energy at {row.start_utc.isoformat()}.")
    eligible = _finite(schedule.pop(row.start_utc), "Eligible energy") / divisor
    if not 0 <= eligible <= row.energy_mwh:
        raise ValueError("Eligible energy must be between zero and metered energy.")
    return eligible


def _settle_interval(
    row: _MeteredObservation,
    eligible_by_time: dict[datetime, float] | None,
    divisor: int,
    windows: tuple[_ContractWindow, ...],
    terms_by_key: _ContractObservations,
) -> PowerIntervalSettlement:
    instant = row.start_utc
    _payment_date(row.payment_date, row.accrual_date)
    eligible = _take_eligible_energy(row, eligible_by_time, divisor)
    allocations: list[PowerAllocation] = []
    lines: list[PowerCashLine] = []
    for contract, begin, end in windows:
        if not begin <= instant < end:
            continue
        key = contract.contract_id, instant
        if key not in terms_by_key:
            raise ValueError(
                f"Missing contract observation for {contract.contract_id} "
                f"at {instant.isoformat()}."
            )
        terms = terms_by_key.pop(key)
        allocation = _allocation(contract, terms, row, eligible)
        allocations.append(allocation)
        lines.extend(_contract_lines(contract, terms, row, allocation))
    allocated = _total(a.allocated_mwh for a in allocations)
    if allocated > nextafter(eligible, inf):
        raise ValueError(
            f"Contracts over-allocate eligible energy at {instant.isoformat()}."
        )
    merchant = row.energy_mwh - min(allocated, eligible)
    lines.append(
        _cash_line("merchant_sale", None, merchant, row.price_per_mwh, row.payment_date)
    )
    return PowerIntervalSettlement(
        instant,
        row.end_utc,
        row.accrual_date,
        row.energy_mwh,
        eligible,
        merchant,
        tuple(allocations),
        tuple(lines),
    )


def settle_power_contracts(
    observations: Iterable[MeteredInterval],
    contracts: Iterable[PowerContract],
    contract_intervals: Iterable[PowerContractInterval],
    *,
    first_day: date,
    end_day: date,
    calendar: Literal["GB", "IE"],
    currency: Literal["GBP", "EUR"],
    energy_unit: Literal["MWh", "kWh"],
    interval_minutes: int,
    pricing_resolution_minutes: int,
    eligible_energy: Mapping[datetime, float] | None = None,
) -> PowerSettlement:
    """Settle one meter ledger using explicit physical and financial contracts.

    Meter prices and dates refer to achieved market sales. If supplied, eligible
    energy covers every UTC interval start in the same units as the meter.
    Contract prices and dated payment terms cover each active metered interval.
    """
    metered = tuple(
        _validated_observations(
            observations,
            first_day=first_day,
            end_day=end_day,
            calendar=calendar,
            currency=currency,
            energy_unit=energy_unit,
            interval_minutes=interval_minutes,
            pricing_resolution_minutes=pricing_resolution_minutes,
        )
    )
    first, stop = metered[0].start_utc, metered[-1].end_utc
    windows = _contract_windows(
        contracts, first, stop, calendar, currency, interval_minutes
    )
    terms_by_key = _contract_observations(contract_intervals)

    if eligible_energy is not None and not isinstance(eligible_energy, Mapping):
        raise ValueError("Eligible energy must be a mapping of UTC interval starts.")
    if eligible_energy is None and any(
        contract.difference_rule != "two_way" for contract, _, _ in windows
    ):
        raise ValueError(
            "Versioned difference rules require resolved eligible energy "
            "for every interval."
        )
    eligible_by_time = (
        None
        if eligible_energy is None
        else {
            _utc(instant, "Eligible energy interval start"): value
            for instant, value in eligible_energy.items()
        }
    )
    divisor = 1000 if energy_unit == "kWh" else 1
    intervals = tuple(
        _settle_interval(row, eligible_by_time, divisor, windows, terms_by_key)
        for row in metered
    )
    if terms_by_key:
        contract_id, instant = next(iter(terms_by_key))
        raise ValueError(
            "Contract observation outside active metered coverage "
            f"for {contract_id} at {instant.isoformat()}."
        )
    if eligible_by_time:
        raise ValueError("Eligible energy includes intervals outside metered coverage.")
    return PowerSettlement(calendar, currency, intervals, _monthly_cash(intervals))

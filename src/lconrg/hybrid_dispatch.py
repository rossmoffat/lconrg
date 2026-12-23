"""Dispatch and settle renewable generation and storage at one AC connection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from types import MappingProxyType
from typing import Literal

from ._settlement import _total
from .battery_dispatch import Battery, BatteryAction, BatteryState, _nonnegative
from .contracts import (
    PowerContract,
    PowerContractInterval,
    PowerSettlement,
    settle_power_contracts,
)
from .dispatch import (
    _FEASIBILITY_TOLERANCE,
    DispatchInterval,
    DispatchProblem,
    DispatchResult,
    DispatchWindow,
    _number,
    _timeline,
    _utc,
)
from .metered import MeteredInterval

_SCHEDULE_TOLERANCE = 1e-9
_HybridMode = Literal["rolling", "perfect_foresight", "precomputed"]


@dataclass(frozen=True)
class HybridPlant:
    """Renewable export takes priority, then storage uses surplus and headroom."""

    battery: Battery
    site_export_limit_mw: float
    renewable_mwh: Mapping[datetime, float]
    rolling_inventory_value_per_mwh: float = 0.0

    def __post_init__(self) -> None:
        """Validate and snapshot availability known at the start of planning."""
        if not isinstance(self.battery, Battery) or self.battery.reserve:
            raise ValueError("Hybrid dispatch requires Battery terms without reserve")
        if not isinstance(self.renewable_mwh, Mapping) or not self.renewable_mwh:
            raise ValueError("Supply renewable MWh by delivery start")
        renewable: dict[datetime, float] = {}
        for instant, energy in self.renewable_mwh.items():
            start = _utc(instant)
            if start in renewable:
                raise ValueError(f"Duplicate renewable MWh at {start}")
            renewable[start] = _nonnegative(energy)
        object.__setattr__(self, "renewable_mwh", MappingProxyType(renewable))
        for field in ("site_export_limit_mw", "rolling_inventory_value_per_mwh"):
            object.__setattr__(self, field, _nonnegative(getattr(self, field)))

    def _connection(self, interval: DispatchInterval) -> tuple[float, float, float]:
        try:
            available = self.renewable_mwh[interval.start]
        except KeyError as exc:
            raise ValueError(f"Missing renewable MWh at {interval.start}") from exc
        limit = _number(self.site_export_limit_mw * interval.hours)
        direct = min(available, limit)
        charge = min(available - direct, self.battery.import_limit_mw * interval.hours)
        discharge = min(limit - direct, self.battery.export_limit_mw * interval.hours)
        return direct, charge, discharge

    def formulate(self, window: DispatchWindow, state: BatteryState) -> DispatchProblem:
        """Formulate incremental storage cash using the visible forecast prices."""
        limits = []
        for period in window.intervals:
            _, charge, discharge = self._connection(period)
            limits.append((charge, discharge))
        return self.battery._formulate(
            window,
            state,
            flow_limits=tuple(limits),
            rolling_inventory_value=self.rolling_inventory_value_per_mwh,
        )

    def apply(
        self,
        interval: DispatchInterval,
        state: BatteryState,
        values: tuple[float, ...],
        position: int,
    ) -> tuple[HybridInterval, BatteryState]:
        """Commit battery AC flows behind the connection and carry the cell state."""
        flow = HybridFlow(*self.battery._solution_flows(values, position))
        row = _settle_interval(self, interval, state, flow, _FEASIBILITY_TOLERANCE)
        return row, row.end_state


@dataclass(frozen=True)
class HybridFlow:
    """One scheduled battery charge and discharge at the internal AC bus in MWh."""

    charge_mwh: float = 0.0
    discharge_mwh: float = 0.0

    def __post_init__(self) -> None:
        """Reject signed and simultaneous flows."""
        for field in ("charge_mwh", "discharge_mwh"):
            object.__setattr__(self, field, _nonnegative(getattr(self, field)))
        if self.charge_mwh and self.discharge_mwh:
            raise ValueError("Hybrid charge and discharge cannot be simultaneous")


@dataclass(frozen=True)
class HybridPrice:
    """Achieved market price and payment date for one delivery."""

    start_utc: datetime
    price_per_mwh: float
    payment_date: date

    def __post_init__(self) -> None:
        """Normalize the delivery start and finite achieved price."""
        object.__setattr__(self, "start_utc", _utc(self.start_utc))
        object.__setattr__(self, "price_per_mwh", _number(self.price_per_mwh))


@dataclass(frozen=True)
class HybridSettlementTerms:
    """Whole local days of settlement and direct-renewable contract terms."""

    first_day: date
    end_day: date
    calendar: Literal["GB", "IE"]
    currency: Literal["GBP", "EUR"]
    interval_minutes: int
    pricing_resolution_minutes: int
    contracts: tuple[PowerContract, ...] = ()
    contract_intervals: tuple[PowerContractInterval, ...] = ()


@dataclass(frozen=True)
class HybridInterval:
    """Renewable and battery flows, losses and carried state for one interval."""

    interval: DispatchInterval
    available_mwh: float
    direct_export_mwh: float
    curtailed_mwh: float
    battery: BatteryAction
    end_state: BatteryState

    @property
    def export_mwh(self) -> float:
        """Total metered AC export, including discharged energy."""
        return self.direct_export_mwh + self.battery.export_mwh


@dataclass(frozen=True)
class HybridMonthlyCash:
    """Nominal payment-month power receipts and same-month battery event costs."""

    month_start: date
    settled_power_cash: float
    battery_event_cost: float

    @property
    def operating_cash(self) -> float:
        """Cash after scheduled battery event costs, before other project items."""
        return _total((self.settled_power_cash, -self.battery_event_cost))


@dataclass(frozen=True)
class HybridSettlement:
    """Physical trace, power contract ledger and net monthly operating cash."""

    mode: _HybridMode
    intervals: tuple[HybridInterval, ...]
    power: PowerSettlement
    months: tuple[HybridMonthlyCash, ...]


def _settle_interval(
    plant: HybridPlant,
    interval: DispatchInterval,
    state: BatteryState,
    flow: HybridFlow,
    tolerance: float,
) -> HybridInterval:
    if not isinstance(flow, HybridFlow):
        raise ValueError("Supply one HybridFlow per interval")
    direct, charge_limit, discharge_limit = plant._connection(interval)
    if (
        flow.charge_mwh > charge_limit + tolerance
        or flow.discharge_mwh > discharge_limit + tolerance
    ):
        raise ValueError(f"Hybrid flow exceeds surplus or headroom at {interval.start}")
    charge = min(flow.charge_mwh, charge_limit)
    discharge = min(flow.discharge_mwh, discharge_limit)
    action, end_state = plant.battery._apply_flows(
        interval, state, charge, discharge, flow_tolerance=tolerance
    )
    available = plant.renewable_mwh[interval.start]
    return HybridInterval(
        interval,
        available,
        direct,
        available - direct - action.import_mwh,
        action,
        end_state,
    )


def _meter(
    rows: tuple[HybridInterval, ...], prices: Sequence[HybridPrice]
) -> tuple[MeteredInterval, ...]:
    observations = []
    for row, price in zip(rows, prices, strict=True):
        if not isinstance(price, HybridPrice) or price.start_utc != row.interval.start:
            raise ValueError("Hybrid prices must match every UTC delivery in order")
        observations.append(
            MeteredInterval(
                row.interval.start,
                row.interval.end,
                row.export_mwh,
                price.price_per_mwh,
                price.payment_date,
            )
        )
    return tuple(observations)


def settle_hybrid_schedule(
    plant: HybridPlant,
    initial_state: BatteryState,
    intervals: Sequence[DispatchInterval],
    flows: Sequence[HybridFlow],
    prices: Sequence[HybridPrice],
    terms: HybridSettlementTerms,
) -> HybridSettlement:
    """Validate and settle a precomputed schedule without calling a solver.

    The values in prices are realised settlement inputs. Battery discharge is
    sold at the market price and excluded from direct renewable eligibility.
    """
    periods = _timeline(intervals)
    plant.battery._validate_delivery(periods, initial_state)
    if set(plant.renewable_mwh) != {period.start for period in periods}:
        raise ValueError("Supply renewable MWh for exactly the settlement deliveries")
    rows = []
    state = initial_state
    for interval, flow in zip(periods, flows, strict=True):
        row = _settle_interval(plant, interval, state, flow, _SCHEDULE_TOLERANCE)
        rows.append(row)
        state = row.end_state
    target = plant.battery.terminal_energy_mwh
    if target is not None and abs(state.stored_mwh - target) > _SCHEDULE_TOLERANCE:
        raise ValueError("Hybrid schedule violates the terminal energy target")

    physical = tuple(rows)
    power = settle_power_contracts(
        _meter(physical, prices),
        terms.contracts,
        terms.contract_intervals,
        first_day=terms.first_day,
        end_day=terms.end_day,
        calendar=terms.calendar,
        currency=terms.currency,
        energy_unit="MWh",
        interval_minutes=terms.interval_minutes,
        pricing_resolution_minutes=terms.pricing_resolution_minutes,
        eligible_energy={row.interval.start: row.direct_export_mwh for row in physical},
    )
    costs: dict[date, list[float]] = defaultdict(list)
    for row, settled in zip(physical, power.intervals, strict=True):
        event = row.battery
        costs[settled.accrual_date.replace(day=1)].extend(
            (event.augmentation_cost, event.replacement_cost)
        )
    months = tuple(
        HybridMonthlyCash(
            month.month_start, month.settled_cash, _total(costs[month.month_start])
        )
        for month in power.months
    )
    for month in months:
        _ = month.operating_cash
    return HybridSettlement("precomputed", physical, power, months)


def settle_hybrid_dispatch(
    plant: HybridPlant,
    initial_state: BatteryState,
    result: DispatchResult[BatteryState, HybridInterval],
    prices: Sequence[HybridPrice],
    terms: HybridSettlementTerms,
) -> HybridSettlement:
    """Reconcile a completed dispatch at outturn, preserving its dispatch mode."""
    if result.termination != "optimal":
        raise ValueError(f"Cannot settle failed hybrid dispatch ({result.termination})")
    settlement = settle_hybrid_schedule(
        plant,
        initial_state,
        tuple(step.interval for step in result.steps),
        tuple(
            HybridFlow(step.action.battery.import_mwh, step.action.battery.export_mwh)
            for step in result.steps
        ),
        prices,
        terms,
    )
    if any(
        row != step.action or row.end_state != step.end_state
        for row, step in zip(settlement.intervals, result.steps, strict=True)
    ):
        raise ValueError("Hybrid settlement inputs differ from the committed dispatch")
    return replace(settlement, mode=result.mode)

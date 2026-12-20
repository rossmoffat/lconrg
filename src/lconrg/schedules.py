"""Reconcile external physical schedules at one shared AC connection."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, datetime
from itertools import tee
from math import ulp
from typing import Literal

from ._settlement import _payment_date, _total
from .dated import _finite
from .metered import (
    MeteredInterval,
    MeteredSettlement,
    _MeteredObservation,
    _resolution,
    _settle_observations,
    _validated_observations,
)

# Cap the allowance for floating-point arithmetic at physical bounds.
_ENERGY_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class RenewableSchedule:
    """Wind or solar AC resource, retained fraction and explicit curtailment."""

    asset: str
    technology: Literal["wind", "solar"]
    capacity_mw: float
    resource_fraction: float
    retained_fraction: float
    curtailed_mwh: float = 0.0


@dataclass(frozen=True, slots=True)
class ThermalSchedule:
    """Scheduled AC generation and fuel-basis heat rate and emissions factor."""

    asset: str
    generation_mwh: float
    heat_rate_mwh_th_per_mwh: float
    emissions_tco2e_per_mwh_th: float


@dataclass(frozen=True, slots=True)
class StorageSpec:
    """Fixed AC power bounds, stored-energy capacity and conversion efficiencies."""

    asset: str
    capacity_mwh: float
    initial_soc_mwh: float
    charge_limit_mw: float
    discharge_limit_mw: float
    charge_efficiency: float
    discharge_efficiency: float


@dataclass(frozen=True, slots=True)
class StorageSchedule:
    """AC bus flows for one battery, both nonnegative."""

    asset: str
    charge_mwh: float = 0.0
    discharge_mwh: float = 0.0


@dataclass(frozen=True, slots=True)
class ScheduleInterval:
    """One interval of external dispatch and supplied export settlement terms."""

    start_utc: datetime
    end_utc: datetime
    price_per_mwh: float
    payment_date: date
    renewables: tuple[RenewableSchedule, ...] = ()
    thermal: tuple[ThermalSchedule, ...] = ()
    storage: tuple[StorageSchedule, ...] = ()


@dataclass(frozen=True, slots=True)
class RenewableEnergy:
    """AC energy before degradation, after degradation and after curtailment."""

    asset: str
    technology: Literal["wind", "solar"]
    resource_mwh: float
    available_mwh: float
    curtailed_mwh: float
    generation_mwh: float


@dataclass(frozen=True, slots=True)
class ThermalEnergy:
    """AC generation, thermal fuel consumption and emissions."""

    asset: str
    generation_mwh: float
    fuel_mwh_th: float
    emissions_tco2e: float


@dataclass(frozen=True, slots=True)
class StorageEnergy:
    """AC flows, internal stored energy and conversion losses."""

    asset: str
    opening_soc_mwh: float
    closing_soc_mwh: float
    charge_mwh: float
    discharge_mwh: float
    charge_loss_mwh: float
    discharge_loss_mwh: float


@dataclass(frozen=True, slots=True)
class ScheduleEnergy:
    """Physical ledger for one UTC interval at the shared connection."""

    start_utc: datetime
    end_utc: datetime
    renewables: tuple[RenewableEnergy, ...]
    thermal: tuple[ThermalEnergy, ...]
    storage: tuple[StorageEnergy, ...]
    generation_mwh: float
    grid_import_mwh: float
    grid_export_mwh: float


@dataclass(frozen=True, slots=True)
class ScheduleSettlement:
    """Physical ledger and existing metered export revenue and cash ledger."""

    intervals: tuple[ScheduleEnergy, ...]
    metered: MeteredSettlement

    @property
    def export_observations(self) -> tuple[MeteredInterval, ...]:
        """Obtain MWh inputs for the existing power contract settlement API."""
        return tuple(
            MeteredInterval(
                row.start_utc,
                row.end_utc,
                row.energy_mwh,
                row.price_per_mwh,
                row.payment_date,
            )
            for row in self.metered.intervals
        )


def _asset(value: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(
            "Asset identifiers must be nonempty strings without outer whitespace."
        )
    return value


def _nonnegative(value: object, label: str) -> float:
    number = _finite(value, label)
    if number < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return number


def _fraction(value: object, label: str, *, positive: bool = False) -> float:
    number = _nonnegative(value, label)
    if number > 1 or (positive and number == 0):
        raise ValueError(
            f"{label} must be {'positive and at most 1' if positive else 'in [0, 1]'}."
        )
    return number


def _within_limit(
    value: float, maximum: float, label: str, *, scale: float = 0
) -> None:
    magnitude = max(abs(value), abs(maximum), scale)
    tolerance = (
        min(_ENERGY_TOLERANCE, 4 * ulp(magnitude))
        if maximum or scale > abs(value)
        else 0.0
    )
    if value - maximum > tolerance:
        raise ValueError(
            f"{label} exceeds its limit ({value:.12g} > {maximum:.12g} MWh)."
        )


def _renewable(row: RenewableSchedule, hours: float) -> RenewableEnergy:
    if not isinstance(row, RenewableSchedule):
        raise ValueError("Each renewable dispatch must be a RenewableSchedule.")
    asset = _asset(row.asset)
    if row.technology not in ("wind", "solar"):
        raise ValueError(f"{asset}: renewable technology must be wind or solar.")
    resource = (
        _nonnegative(row.capacity_mw, "Renewable capacity")
        * hours
        * _fraction(row.resource_fraction, "Resource fraction")
    )
    available = resource * _fraction(row.retained_fraction, "Retained fraction")
    curtailed = _nonnegative(row.curtailed_mwh, "Curtailment")
    _within_limit(curtailed, available, f"{asset}: curtailment")
    curtailed = min(curtailed, available)
    return RenewableEnergy(
        asset, row.technology, resource, available, curtailed, available - curtailed
    )


def _thermal(row: ThermalSchedule) -> ThermalEnergy:
    if not isinstance(row, ThermalSchedule):
        raise ValueError("Each thermal dispatch must be a ThermalSchedule.")
    asset = _asset(row.asset)
    generation = _nonnegative(row.generation_mwh, "Thermal generation")
    heat_rate = _finite(row.heat_rate_mwh_th_per_mwh, "Heat rate")
    if heat_rate <= 0:
        raise ValueError(f"{asset}: heat rate must be positive.")
    fuel = _finite(generation * heat_rate, "Thermal fuel")
    factor = _nonnegative(row.emissions_tco2e_per_mwh_th, "Fuel emissions factor")
    return ThermalEnergy(asset, generation, fuel, _finite(fuel * factor, "Emissions"))


@dataclass(slots=True)
class _Battery:
    asset: str
    soc: float
    capacity: float
    charge_limit: float
    discharge_limit: float
    charge_efficiency: float
    discharge_efficiency: float
    compensation: float = 0.0

    @classmethod
    def from_spec(cls, spec: StorageSpec, hours: float) -> "_Battery":
        if not isinstance(spec, StorageSpec):
            raise ValueError("Each storage specification must be a StorageSpec.")
        asset = _asset(spec.asset)
        capacity = _nonnegative(spec.capacity_mwh, "Storage capacity")
        opening = _nonnegative(spec.initial_soc_mwh, "Initial state of charge")
        if opening > capacity:
            raise ValueError(
                f"{asset}: initial state of charge exceeds storage capacity."
            )
        return cls(
            asset,
            opening,
            capacity,
            _nonnegative(spec.charge_limit_mw, "Storage charge limit") * hours,
            _nonnegative(spec.discharge_limit_mw, "Storage discharge limit") * hours,
            _fraction(spec.charge_efficiency, "Charge efficiency", positive=True),
            _fraction(spec.discharge_efficiency, "Discharge efficiency", positive=True),
        )

    def apply(self, flow: StorageSchedule) -> StorageEnergy:
        charge = _nonnegative(flow.charge_mwh, "AC charge")
        discharge = _nonnegative(flow.discharge_mwh, "AC discharge")
        if charge and discharge:
            raise ValueError(
                f"{self.asset}: simultaneous battery charge and discharge."
            )
        _within_limit(charge, self.charge_limit, f"{self.asset}: charge power")
        _within_limit(discharge, self.discharge_limit, f"{self.asset}: discharge power")
        opening = self.soc
        stored = charge * self.charge_efficiency
        withdrawn = _finite(
            discharge / self.discharge_efficiency, "Stored energy withdrawal"
        )
        # Compensated addition prevents accumulated roundoff at SOC bounds.
        adjustment = (stored - withdrawn) - self.compensation
        closing = _finite(opening + adjustment, "Closing state of charge")
        tolerance = min(_ENERGY_TOLERANCE, 1e-12 * self.capacity)
        if closing - self.capacity > tolerance:
            raise ValueError(
                f"{self.asset}: state of charge exceeds its limit "
                f"({closing:.12g} > {self.capacity:.12g} MWh)."
            )
        if -closing > (tolerance if opening else 0):
            raise ValueError(f"{self.asset}: storage depletion ({-closing:.12g} MWh).")
        self.soc = min(max(closing, 0), self.capacity)
        self.compensation = (
            (closing - opening) - adjustment if self.soc == closing else 0.0
        )
        return StorageEnergy(
            self.asset,
            opening,
            self.soc,
            charge,
            discharge,
            charge - stored,
            withdrawn - discharge,
        )


def _flows(
    row: ScheduleInterval,
    hours: float,
    batteries: dict[str, _Battery],
    technologies: dict[str, str],
    import_limit: float,
    export_limit: float,
) -> ScheduleEnergy:
    renewables = tuple(_renewable(item, hours) for item in row.renewables)
    thermal = tuple(_thermal(item) for item in row.thermal)
    names: set[str] = set()
    for asset, technology in (
        *((item.asset, item.technology) for item in renewables),
        *((item.asset, "thermal") for item in thermal),
    ):
        if asset in names or asset in batteries:
            raise ValueError(f"{asset}: duplicate generation or storage identifier.")
        if technologies.setdefault(asset, technology) != technology:
            raise ValueError(f"{asset}: generator technology changes across intervals.")
        names.add(asset)
    flows: dict[str, StorageSchedule] = {}
    for flow in row.storage:
        if not isinstance(flow, StorageSchedule):
            raise ValueError("Each storage dispatch must be a StorageSchedule.")
        asset = _asset(flow.asset)
        if asset not in batteries:
            raise ValueError(f"{asset}: storage flow has no storage specification.")
        if asset in flows:
            raise ValueError(f"{asset}: duplicate storage flow.")
        flows[asset] = flow
    storage = tuple(
        battery.apply(flows.get(asset, StorageSchedule(asset)))
        for asset, battery in batteries.items()
    )
    generators: tuple[RenewableEnergy | ThermalEnergy, ...] = (*renewables, *thermal)
    generation_flows = tuple(item.generation_mwh for item in generators)
    generation = _total(generation_flows)
    bus_flows = (
        *generation_flows,
        *(item.discharge_mwh for item in storage),
        *(-item.charge_mwh for item in storage),
    )
    net = _total(bus_flows)
    # Aggregate pre-curtailment energy captures cancellation across assets.
    scale = max(
        max(map(abs, bus_flows), default=0.0),
        sum(item.available_mwh for item in renewables),
    )
    imported, exported = max(0.0, -net), max(0.0, net)
    _within_limit(imported, import_limit, "Shared connection import", scale=scale)
    _within_limit(exported, export_limit, "Shared connection export", scale=scale)
    imported, exported = min(imported, import_limit), min(exported, export_limit)
    return ScheduleEnergy(
        row.start_utc,
        row.end_utc,
        renewables,
        thermal,
        storage,
        generation,
        imported,
        exported,
    )


def settle_generation_schedule(
    intervals: Iterable[ScheduleInterval],
    storage_specs: Iterable[StorageSpec] = (),
    *,
    first_day: date,
    end_day: date,
    calendar: Literal["GB", "IE"],
    currency: Literal["GBP", "EUR"],
    interval_minutes: int,
    pricing_resolution_minutes: int,
    import_limit_mw: float,
    export_limit_mw: float,
) -> ScheduleSettlement:
    """Map external dispatch to an interval energy ledger and dated export cash."""
    hours = (
        _resolution(interval_minutes, pricing_resolution_minutes).total_seconds() / 3600
    )
    import_limit = _nonnegative(import_limit_mw, "Connection import limit") * hours
    export_limit = _nonnegative(export_limit_mw, "Connection export limit") * hours
    batteries: dict[str, _Battery] = {}
    for spec in storage_specs:
        battery = _Battery.from_spec(spec, hours)
        if battery.asset in batteries:
            raise ValueError(f"{battery.asset}: duplicate storage specification.")
        batteries[battery.asset] = battery
    technologies: dict[str, str] = {}
    energy: list[ScheduleEnergy] = []

    def meter_inputs(rows: Iterable[ScheduleInterval]) -> Iterable[MeteredInterval]:
        for row in rows:
            if not isinstance(row, ScheduleInterval):
                raise ValueError("Each schedule row must be a ScheduleInterval.")
            yield MeteredInterval(
                row.start_utc, row.end_utc, 0, row.price_per_mwh, row.payment_date
            )

    # Validate each grid boundary before applying its stateful battery dispatch.
    meter_rows, dispatch_rows = tee(intervals)
    validated = _validated_observations(
        meter_inputs(meter_rows),
        first_day=first_day,
        end_day=end_day,
        calendar=calendar,
        currency=currency,
        energy_unit="MWh",
        interval_minutes=interval_minutes,
        pricing_resolution_minutes=pricing_resolution_minutes,
    )

    def net_exports() -> Iterable[_MeteredObservation]:
        for meter, row in zip(validated, dispatch_rows, strict=True):
            try:
                _payment_date(meter.payment_date, meter.accrual_date)
                physical = _flows(
                    replace(row, start_utc=meter.start_utc, end_utc=meter.end_utc),
                    hours,
                    batteries,
                    technologies,
                    import_limit,
                    export_limit,
                )
            except ValueError as exc:
                raise ValueError(f"{meter.start_utc.isoformat()}: {exc}") from exc
            energy.append(physical)
            yield replace(meter, energy_mwh=physical.grid_export_mwh)

    # Settle only shared-connection exports, through the existing meter ledger.
    metered = _settle_observations(net_exports(), calendar=calendar, currency=currency)
    return ScheduleSettlement(tuple(energy), metered)

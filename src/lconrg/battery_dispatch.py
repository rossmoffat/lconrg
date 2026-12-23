"""Single-battery dispatch with explicit storage and capacity accounting."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise
from types import MappingProxyType
from typing import TypeVar

from .dispatch import (
    DispatchConstraint,
    DispatchInterval,
    DispatchProblem,
    DispatchVariable,
    DispatchWindow,
    _number,
    _utc,
)

_OPENING_COLUMNS = 2
_PERIOD_COLUMNS = 6


def _nonnegative(value: float) -> float:
    value = _number(value)
    if value < 0:
        raise ValueError("Battery quantities and costs must be non-negative")
    return value


@dataclass(frozen=True)
class BatteryState:
    """Stored and usable cell energy in MWh at the end of a delivery interval."""

    stored_mwh: float
    capacity_mwh: float
    delivery_end: datetime | None = None

    def __post_init__(self) -> None:
        """Validate the state and normalize its optional continuation timestamp."""
        stored = _nonnegative(self.stored_mwh)
        capacity = _nonnegative(self.capacity_mwh)
        if stored > capacity:
            raise ValueError("Battery stored energy exceeds usable capacity")
        object.__setattr__(self, "stored_mwh", stored)
        object.__setattr__(self, "capacity_mwh", capacity)
        if self.delivery_end is not None:
            object.__setattr__(self, "delivery_end", _utc(self.delivery_end))


@dataclass(frozen=True)
class BatteryMaintenance:
    """Scheduled start-of-delivery augmentation or full replacement."""

    augment_mwh: float = 0.0
    replacement_capacity_mwh: float | None = None
    cost: float = 0.0

    def __post_init__(self) -> None:
        """Require a single capacity change and validate its cost."""
        augment = _nonnegative(self.augment_mwh)
        cost = _nonnegative(self.cost)
        replacement = self.replacement_capacity_mwh
        if replacement is None:
            if augment <= 0:
                raise ValueError(
                    "Battery augmentation requires positive added capacity"
                )
        else:
            replacement = _nonnegative(replacement)
            if replacement <= 0 or augment:
                raise ValueError(
                    "Battery replacement requires positive new capacity alone"
                )
        object.__setattr__(self, "augment_mwh", augment)
        object.__setattr__(self, "replacement_capacity_mwh", replacement)
        object.__setattr__(self, "cost", cost)


@dataclass(frozen=True)
class BatteryReserve:
    """Fixed reserve commitment, positive MW for export and negative for import."""

    power_mw: float
    activation_hours: float
    capacity_price_per_mw_hour: float = 0.0

    def __post_init__(self) -> None:
        """Validate the signed power, delivery duration and contracted price."""
        power = _number(self.power_mw)
        hours = _nonnegative(self.activation_hours)
        if not power or not hours:
            raise ValueError(
                "Battery reserve requires nonzero power and positive duration"
            )
        object.__setattr__(self, "power_mw", power)
        object.__setattr__(self, "activation_hours", hours)
        object.__setattr__(
            self, "capacity_price_per_mw_hour", _number(self.capacity_price_per_mw_hour)
        )


@dataclass(frozen=True)
class BatteryAction:
    """AC flows, cell-side losses, capacity movements and contract cash."""

    import_mwh: float
    export_mwh: float
    charge_conversion_loss_mwh: float
    discharge_conversion_loss_mwh: float
    standing_loss_mwh: float
    replacement_energy_loss_mwh: float
    calendar_capacity_loss_mwh: float
    cycling_capacity_loss_mwh: float
    added_capacity_mwh: float
    retired_capacity_mwh: float
    augmentation_cost: float
    replacement_cost: float
    reserve_mw: float
    reserve_activation_hours: float
    reserve_cash: float

    def margin(self, *, power_price_per_mwh: float) -> float:
        """Settle committed AC flows at the supplied price in the contract currency."""
        return (
            (self.export_mwh - self.import_mwh) * _number(power_price_per_mwh)
            + self.reserve_cash
            - self.augmentation_cost
            - self.replacement_cost
        )


_ScheduleItem = TypeVar("_ScheduleItem")


def _schedule(
    entries: Mapping[datetime, _ScheduleItem], kind: type[_ScheduleItem]
) -> Mapping[datetime, _ScheduleItem]:
    if not isinstance(entries, Mapping):
        raise ValueError("Battery schedules must map delivery starts to terms")
    schedule: dict[datetime, _ScheduleItem] = {}
    for start, value in entries.items():
        delivery = _utc(start)
        if delivery in schedule or not isinstance(value, kind):
            raise ValueError("Invalid or duplicate battery schedule entry")
        schedule[delivery] = value
    return MappingProxyType(schedule)


@dataclass(frozen=True)
class Battery:
    """Dispatch a battery against AC power prices with caller-supplied asset terms."""

    import_limit_mw: float
    export_limit_mw: float
    charge_efficiency: float
    discharge_efficiency: float
    hourly_energy_retention: float = 1.0
    calendar_fade_mwh_per_hour: float = 0.0
    cycle_fade_mwh_per_cell_mwh: float = 0.0
    terminal_energy_mwh: float | None = None
    terminal_value_per_mwh: float = 0.0
    maintenance: Mapping[datetime, BatteryMaintenance] = field(default_factory=dict)
    reserve: Mapping[datetime, BatteryReserve] = field(default_factory=dict)

    _scheduled_starts: tuple[datetime, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Normalize finite assumptions and snapshot the fixed delivery schedules."""
        for name in (
            "charge_efficiency",
            "discharge_efficiency",
            "hourly_energy_retention",
        ):
            value = _number(getattr(self, name))
            if not 0 < value <= 1:
                raise ValueError("Battery efficiencies and retention must be in (0, 1]")
            object.__setattr__(self, name, value)
        for name in (
            "import_limit_mw",
            "export_limit_mw",
            "calendar_fade_mwh_per_hour",
            "cycle_fade_mwh_per_cell_mwh",
        ):
            object.__setattr__(self, name, _nonnegative(getattr(self, name)))
        if self.cycle_fade_mwh_per_cell_mwh > 1:
            raise ValueError("Battery cycling fade must be at most one per cell MWh")
        if self.terminal_energy_mwh is not None:
            object.__setattr__(
                self, "terminal_energy_mwh", _nonnegative(self.terminal_energy_mwh)
            )
        object.__setattr__(
            self, "terminal_value_per_mwh", _number(self.terminal_value_per_mwh)
        )
        object.__setattr__(
            self, "maintenance", _schedule(self.maintenance, BatteryMaintenance)
        )
        object.__setattr__(self, "reserve", _schedule(self.reserve, BatteryReserve))
        starts = tuple(sorted(self.maintenance.keys() | self.reserve.keys()))
        object.__setattr__(self, "_scheduled_starts", starts)

    def terminal_value(self, state: BatteryState) -> float:
        """Value remaining inventory separately from realised contract cash."""
        return _number(state.stored_mwh * self.terminal_value_per_mwh)

    def formulate(self, window: DispatchWindow, state: BatteryState) -> DispatchProblem:
        """Form a duration-aware mixed-integer problem from a point-in-time window."""
        return self._formulate(window, state)

    def _validate_delivery(
        self, intervals: tuple[DispatchInterval, ...], state: BatteryState
    ) -> None:
        if not isinstance(state, BatteryState):
            raise ValueError("Battery dispatch requires a BatteryState")
        if (
            state.delivery_end is not None and state.delivery_end != intervals[0].start
        ) or any(prior.end != current.start for prior, current in pairwise(intervals)):
            raise ValueError("Battery dispatch requires contiguous delivery intervals")
        starts = {interval.start for interval in intervals}
        first = bisect_left(self._scheduled_starts, intervals[0].start)
        stop = bisect_left(self._scheduled_starts, intervals[-1].end)
        if any(start not in starts for start in self._scheduled_starts[first:stop]):
            raise ValueError("Battery schedules must align with delivery starts")

    def _formulate(
        self,
        window: DispatchWindow,
        state: BatteryState,
        *,
        flow_limits: tuple[tuple[float, float], ...] | None = None,
        rolling_inventory_value: float = 0,
    ) -> DispatchProblem:
        self._validate_delivery(window.intervals, state)
        variables = [
            DispatchVariable(0, state.stored_mwh, state.stored_mwh),
            DispatchVariable(0, state.capacity_mwh, state.capacity_mwh),
        ]
        constraints: list[DispatchConstraint] = []
        for position, (interval, market) in enumerate(
            zip(window.intervals, window.market, strict=True)
        ):
            last = position == len(window.intervals) - 1
            inventory_value = (
                (
                    self.terminal_value_per_mwh
                    if window.reaches_end
                    else rolling_inventory_value
                )
                if last
                else 0.0
            )
            self._add_period(
                variables,
                constraints,
                interval,
                market,
                terminal=window.reaches_end and last,
                inventory_value=inventory_value,
                flow_limits=None if flow_limits is None else flow_limits[position],
            )
        return DispatchProblem(tuple(variables), tuple(constraints), presolve=False)

    def _add_period(
        self,
        variables: list[DispatchVariable],
        constraints: list[DispatchConstraint],
        interval: DispatchInterval,
        market: Mapping[str, float],
        *,
        terminal: bool,
        inventory_value: float,
        flow_limits: tuple[float, float] | None,
    ) -> None:
        try:
            price = _number(market["power_price_per_mwh"])
        except KeyError as exc:
            raise ValueError(
                "Missing battery market field power_price_per_mwh"
            ) from exc
        hours = interval.hours
        event = self.maintenance.get(interval.start)
        reserve = self.reserve.get(interval.start)
        up_mw = max(0.0, reserve.power_mw) if reserve else 0.0
        down_mw = max(0.0, -reserve.power_mw) if reserve else 0.0
        activation = reserve.activation_hours if reserve else 0.0
        if activation > hours:
            raise ValueError("Battery reserve activation exceeds the delivery duration")
        if flow_limits is None:
            import_energy = self.import_limit_mw * hours
            export_energy = self.export_limit_mw * hours
        else:
            import_energy, export_energy = flow_limits
        charge_price = price if flow_limits is None else 0.0
        cell_import = self.charge_efficiency
        cell_export = 1 / self.discharge_efficiency
        fade = self.cycle_fade_mwh_per_cell_mwh
        retain = self.hourly_energy_retention**hours
        calendar = self.calendar_fade_mwh_per_hour * hours
        replacement = event.replacement_capacity_mwh if event else None
        augment = event.augment_mwh if event else 0.0

        old_energy, old_capacity = len(variables) - 2, len(variables) - 1
        charge, discharge, charging, _, energy, capacity = range(
            len(variables), len(variables) + _PERIOD_COLUMNS
        )
        fixed_cash = (up_mw + down_mw) * hours * (
            reserve.capacity_price_per_mw_hour if reserve else 0.0
        ) - (event.cost if event else 0.0)
        if flow_limits is None:
            charging_mode = DispatchVariable(
                0, int(down_mw > 0), int(up_mw == 0), integer=True
            )
        else:
            # Surplus charge and residual export headroom are mutually exclusive.
            direction = int(import_energy > 0)
            charging_mode = DispatchVariable(0, direction, direction)
        variables.extend(
            (
                DispatchVariable(-charge_price, upper=import_energy),
                DispatchVariable(price, upper=export_energy),
                charging_mode,
                DispatchVariable(fixed_cash, 1, 1),
                DispatchVariable(inventory_value),
                DispatchVariable(0),
            )
        )
        capacity_change = (
            replacement if replacement is not None else augment
        ) - calendar
        constraints.extend(
            (
                DispatchConstraint(((charge, 1), (charging, -import_energy)), upper=0),
                DispatchConstraint(
                    ((discharge, cell_export), (charging, export_energy * cell_export)),
                    upper=export_energy * cell_export,
                ),
                DispatchConstraint(
                    ((charge, 1),), upper=import_energy - down_mw * hours
                ),
                DispatchConstraint(
                    ((discharge, 1),), upper=export_energy - up_mw * hours
                ),
                DispatchConstraint(
                    (
                        (energy, 1),
                        (old_energy, -retain if replacement is None else 0),
                        (charge, -cell_import),
                        (discharge, cell_export),
                    ),
                    0,
                    0,
                ),
                DispatchConstraint(
                    (
                        (capacity, 1),
                        (old_capacity, -1 if replacement is None else 0),
                        (charge, fade * cell_import),
                        (discharge, fade * cell_export),
                    ),
                    capacity_change,
                    capacity_change,
                ),
                DispatchConstraint(
                    ((energy, 1),), lower=up_mw * activation * cell_export
                ),
                DispatchConstraint(
                    ((energy, 1), (capacity, -1)),
                    upper=-down_mw * activation * cell_import * (1 + fade),
                ),
            )
        )
        if terminal and self.terminal_energy_mwh is not None:
            target = self.terminal_energy_mwh
            constraints.append(DispatchConstraint(((energy, 1),), target, target))

    def _solution_flows(
        self, values: tuple[float, ...], position: int
    ) -> tuple[float, float]:
        offset = _OPENING_COLUMNS + _PERIOD_COLUMNS * position
        charging = bool(round(values[offset + 2]))
        imported = max(0.0, values[offset]) if charging else 0.0
        exported = 0.0 if charging else max(0.0, values[offset + 1])
        return imported, exported

    def apply(
        self,
        interval: DispatchInterval,
        state: BatteryState,
        values: tuple[float, ...],
        position: int,
    ) -> tuple[BatteryAction, BatteryState]:
        """Account for realised quantities from a committed solver action."""
        return self._apply_flows(
            interval, state, *self._solution_flows(values, position)
        )

    def _apply_flows(
        self,
        interval: DispatchInterval,
        state: BatteryState,
        imported: float,
        exported: float,
        *,
        flow_tolerance: float | None = None,
    ) -> tuple[BatteryAction, BatteryState]:
        event = self.maintenance.get(interval.start)
        reserve = self.reserve.get(interval.start)
        replacement = event.replacement_capacity_mwh if event else None
        retired = state.capacity_mwh if replacement is not None else 0.0
        discarded = state.stored_mwh if replacement is not None else 0.0
        added = (
            replacement
            if replacement is not None
            else (event.augment_mwh if event else 0.0)
        )
        opening = state.stored_mwh - discarded
        standing = opening * (1 - self.hourly_energy_retention**interval.hours)
        calendar = self.calendar_fade_mwh_per_hour * interval.hours
        fade = self.cycle_fade_mwh_per_cell_mwh
        capacity_before_cycling = (
            replacement if replacement is not None else state.capacity_mwh + added
        ) - calendar
        if flow_tolerance is not None:
            retained = opening - standing
            charge_limit = max(0.0, capacity_before_cycling - retained) / (
                self.charge_efficiency * (1 + fade)
            )
            discharge_limit = retained * self.discharge_efficiency
            if (
                imported > charge_limit + flow_tolerance
                or exported > discharge_limit + flow_tolerance
            ):
                raise ValueError(
                    f"Battery schedule violates cell bounds at {interval.start}"
                )
            imported = min(imported, charge_limit)
            exported = min(exported, discharge_limit)
        added_to_cells = imported * self.charge_efficiency
        removed_from_cells = exported / self.discharge_efficiency
        cycling = fade * (added_to_cells + removed_from_cells)
        capacity = capacity_before_cycling - cycling
        stored = opening - standing + added_to_cells - removed_from_cells
        if flow_tolerance is not None and (
            capacity < -flow_tolerance
            or not -flow_tolerance <= stored <= capacity + flow_tolerance
        ):
            raise ValueError(
                f"Battery schedule violates cell bounds at {interval.start}"
            )
        capacity = max(0.0, capacity)
        stored = min(capacity, max(0.0, stored))
        action = BatteryAction(
            import_mwh=imported,
            export_mwh=exported,
            charge_conversion_loss_mwh=imported - added_to_cells,
            discharge_conversion_loss_mwh=removed_from_cells - exported,
            standing_loss_mwh=standing,
            replacement_energy_loss_mwh=discarded,
            calendar_capacity_loss_mwh=calendar,
            cycling_capacity_loss_mwh=cycling,
            added_capacity_mwh=added,
            retired_capacity_mwh=retired,
            augmentation_cost=event.cost if event and replacement is None else 0.0,
            replacement_cost=event.cost if event and replacement is not None else 0.0,
            reserve_mw=reserve.power_mw if reserve else 0.0,
            reserve_activation_hours=reserve.activation_hours if reserve else 0.0,
            reserve_cash=abs(reserve.power_mw)
            * interval.hours
            * reserve.capacity_price_per_mw_hour
            if reserve
            else 0.0,
        )
        return action, BatteryState(stored, capacity, interval.end)

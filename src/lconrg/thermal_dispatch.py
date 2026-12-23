"""Single-unit thermal commitment using the point-in-time dispatch boundary."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise

from .dispatch import (
    DispatchConstraint,
    DispatchInterval,
    DispatchProblem,
    DispatchVariable,
    DispatchWindow,
    _number,
    _utc,
)

_ZERO = timedelta()


def _nonnegative(value: float) -> float:
    value = _number(value)
    if value < 0:
        raise ValueError("Thermal parameters must be non-negative")
    return value


def _duration(value: timedelta) -> None:
    if not isinstance(value, timedelta) or value < _ZERO:
        raise ValueError("Thermal durations must be non-negative timedeltas")


@dataclass(frozen=True)
class ThermalState:
    """Status, preceding scheduled MW and elapsed time in that status."""

    on: bool
    output_mw: float
    elapsed: timedelta
    delivery_end: datetime | None = None

    def __post_init__(self) -> None:
        """Validate the preceding output and normalize the continuation timestamp."""
        output = _nonnegative(self.output_mw)
        _duration(self.elapsed)
        if type(self.on) is not bool or (not self.on and output != 0):
            raise ValueError("An off thermal unit must have zero output")
        object.__setattr__(self, "output_mw", output)
        if self.delivery_end is not None:
            object.__setattr__(self, "delivery_end", _utc(self.delivery_end))


@dataclass(frozen=True)
class ThermalAction:
    """One committed delivery and its physical quantities and event costs."""

    output_mw: float
    generation_mwh: float
    fuel_mwh: float
    emissions_t: float
    startup: bool
    shutdown: bool
    operating_cost: float
    transition_cost: float

    def margin(
        self,
        *,
        power_price_per_mwh: float,
        fuel_price_per_mwh: float,
        carbon_price_per_t: float,
    ) -> float:
        """Value this fixed action at supplied prices in one currency."""
        return (
            self.generation_mwh * _number(power_price_per_mwh)
            - self.fuel_mwh * _number(fuel_price_per_mwh)
            - self.emissions_t * _number(carbon_price_per_t)
            - self.operating_cost
            - self.transition_cost
        )


@dataclass(frozen=True)
class ThermalUnit:
    """A dispatch model with an exact piecewise linear heat-input curve.

    Curve pairs are (net electrical MW, total fuel MWh per hour). The first
    and last points define the minimum and nameplate output while online.
    """

    fuel_curve: tuple[tuple[float, float], ...]
    emissions_t_per_fuel_mwh: float
    variable_cost_per_mwh: float = 0.0
    startup_cost: float = 0.0
    shutdown_cost: float = 0.0
    minimum_on: timedelta = _ZERO
    minimum_off: timedelta = _ZERO
    ramp_up_mw_per_hour: float | None = None
    ramp_down_mw_per_hour: float | None = None
    startup_max_mw: float | None = None
    shutdown_max_mw: float | None = None

    def __post_init__(self) -> None:
        """Snapshot the fuel curve and validate the operating limits."""
        curve = tuple((_number(mw), _nonnegative(fuel)) for mw, fuel in self.fuel_curve)
        if (
            not curve
            or curve[0][0] <= 0
            or any(
                left[0] >= right[0] or left[1] > right[1]
                for left, right in pairwise(curve)
            )
        ):
            raise ValueError(
                "Thermal fuel curve requires increasing positive MW "
                "and non-decreasing fuel consumption"
            )
        object.__setattr__(self, "fuel_curve", curve)
        for field in (
            "emissions_t_per_fuel_mwh",
            "variable_cost_per_mwh",
            "startup_cost",
            "shutdown_cost",
        ):
            object.__setattr__(self, field, _nonnegative(getattr(self, field)))
        for field in (
            "ramp_up_mw_per_hour",
            "ramp_down_mw_per_hour",
            "startup_max_mw",
            "shutdown_max_mw",
        ):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _nonnegative(value))
        _duration(self.minimum_on)
        _duration(self.minimum_off)

    def formulate(self, window: DispatchWindow, state: ThermalState) -> DispatchProblem:
        """Build commitment and load constraints for the supplied forecast window."""
        minimum, _ = self.fuel_curve[0]
        maximum, _ = self.fuel_curve[-1]
        if not isinstance(state, ThermalState) or (
            state.on and not minimum <= state.output_mw <= maximum
        ):
            raise ValueError("Initial thermal state conflicts with the fuel curve")
        origin = window.intervals[0].start
        if (state.delivery_end is not None and state.delivery_end != origin) or any(
            prior.end != current.start for prior, current in pairwise(window.intervals)
        ):
            raise ValueError("Thermal dispatch requires contiguous delivery intervals")

        segments = tuple(pairwise(self.fuel_curve)) or (
            (self.fuel_curve[0], self.fuel_curve[0]),
        )
        stride = 4 + 2 * len(segments)
        variables = [
            DispatchVariable(0, state.output_mw, state.output_mw),
            DispatchVariable(0, int(state.on), int(state.on), integer=True),
        ]
        constraints: list[DispatchConstraint] = []
        previous_power, previous_on = 0, 1
        residual = (self.minimum_on if state.on else self.minimum_off) - state.elapsed
        startup_cap = (
            maximum
            if self.startup_max_mw is None
            else min(maximum, self.startup_max_mw)
        )
        shutdown_cap = (
            maximum
            if self.shutdown_max_mw is None
            else min(maximum, self.shutdown_max_mw)
        )
        for interval, market in zip(window.intervals, window.market, strict=True):
            try:
                power_price = _number(market["power_price_per_mwh"])
                fuel_price = _number(market["fuel_price_per_mwh"])
                carbon_price = _number(market["carbon_price_per_t"])
                available = _nonnegative(market["available_mw"])
            except KeyError as exc:
                raise ValueError(f"Missing thermal market field {exc.args[0]}") from exc
            if available > maximum:
                raise ValueError("Thermal availability exceeds nameplate MW")

            hours = interval.hours
            power, on, start, stop = range(len(variables), len(variables) + 4)
            carried = interval.start - origin < residual
            variables.extend(
                (
                    DispatchVariable(
                        (power_price - self.variable_cost_per_mwh) * hours,
                        upper=available,
                    ),
                    DispatchVariable(
                        0,
                        lower=int(carried and state.on),
                        upper=int(not carried or state.on),
                        integer=True,
                    ),
                    DispatchVariable(-self.startup_cost, upper=1, integer=True),
                    DispatchVariable(-self.shutdown_cost, upper=1, integer=True),
                )
            )
            constraints.extend(
                (
                    DispatchConstraint(
                        ((on, 1), (previous_on, -1), (start, -1), (stop, 1)), 0, 0
                    ),
                    DispatchConstraint(((start, 1), (stop, 1)), upper=1),
                    DispatchConstraint(((power, 1), (on, -minimum)), lower=0),
                    DispatchConstraint(((power, 1), (on, -available)), upper=0),
                )
            )
            if available < minimum:
                constraints.append(DispatchConstraint(((on, 1),), upper=0))

            on_terms: list[tuple[int, float]] = [(on, -1)]
            power_terms: list[tuple[int, float]] = [(power, -1)]
            fuel_cost = (
                fuel_price + carbon_price * self.emissions_t_per_fuel_mwh
            ) * hours
            for (low_mw, low_fuel), (high_mw, high_fuel) in segments:
                selected, fraction = len(variables), len(variables) + 1
                variables.extend(
                    (
                        DispatchVariable(-fuel_cost * low_fuel, upper=1, integer=True),
                        DispatchVariable(-fuel_cost * (high_fuel - low_fuel), upper=1),
                    )
                )
                constraints.append(
                    DispatchConstraint(((fraction, 1), (selected, -1)), upper=0)
                )
                on_terms.append((selected, 1))
                power_terms.extend(((selected, low_mw), (fraction, high_mw - low_mw)))
            constraints.extend(
                (
                    DispatchConstraint(tuple(on_terms), 0, 0),
                    DispatchConstraint(tuple(power_terms), 0, 0),
                )
            )

            # Startup and shutdown constrain the online level at the transition.
            constraints.extend(
                (
                    DispatchConstraint(
                        ((power, 1), (start, maximum - startup_cap)), upper=maximum
                    ),
                    DispatchConstraint(
                        ((previous_power, 1), (stop, maximum - shutdown_cap)),
                        upper=maximum,
                    ),
                )
            )
            # An ordinary ramp only binds when both scheduled levels are online.
            if self.ramp_up_mw_per_hour is not None:
                constraints.append(
                    DispatchConstraint(
                        ((power, 1), (previous_power, -1), (start, -maximum)),
                        upper=min(maximum, self.ramp_up_mw_per_hour * hours),
                    )
                )
            if self.ramp_down_mw_per_hour is not None:
                constraints.append(
                    DispatchConstraint(
                        ((previous_power, 1), (power, -1), (stop, -maximum)),
                        upper=min(maximum, self.ramp_down_mw_per_hour * hours),
                    )
                )
            previous_power, previous_on = power, on

        constraints.extend(self._minimum_duration_rows(window.intervals, stride))
        # Older HiGHS presolve can misclassify commitment with fixed off states.
        return DispatchProblem(tuple(variables), tuple(constraints), presolve=False)

    def _minimum_duration_rows(
        self, intervals: tuple[DispatchInterval, ...], stride: int
    ) -> list[DispatchConstraint]:
        rows: list[DispatchConstraint] = []
        minimum_on_or_off = max(self.minimum_on, self.minimum_off)
        for position, current in enumerate(intervals):
            on = 3 + position * stride
            for offset in range(1, len(intervals) - position):
                future = intervals[position + offset]
                elapsed = future.start - current.start
                if elapsed >= minimum_on_or_off:
                    break
                future_on = on + offset * stride
                if elapsed < self.minimum_on:
                    rows.append(
                        DispatchConstraint(((future_on, 1), (on + 1, -1)), lower=0)
                    )
                if elapsed < self.minimum_off:
                    rows.append(
                        DispatchConstraint(((future_on, 1), (on + 2, 1)), upper=1)
                    )

        return rows

    def apply(
        self,
        interval: DispatchInterval,
        state: ThermalState,
        values: tuple[float, ...],
        position: int,
    ) -> tuple[ThermalAction, ThermalState]:
        """Decode one committed action and advance the actual duration clock."""
        stride = 4 + 2 * max(1, len(self.fuel_curve) - 1)
        power = 2 + position * stride
        on = bool(round(values[power + 1]))
        output = 0.0
        fuel = 0.0
        if on:
            output = min(
                self.fuel_curve[-1][0], max(self.fuel_curve[0][0], values[power])
            )
            fuel_rate = self.fuel_curve[0][1]
            for (low_mw, low_fuel), (high_mw, high_fuel) in pairwise(self.fuel_curve):
                if output <= high_mw:
                    fuel_rate = low_fuel + (high_fuel - low_fuel) * (
                        (output - low_mw) / (high_mw - low_mw)
                    )
                    break
            fuel = fuel_rate * interval.hours
        startup = on and not state.on
        shutdown = not on and state.on
        generation = output * interval.hours
        action = ThermalAction(
            output,
            generation,
            fuel,
            fuel * self.emissions_t_per_fuel_mwh,
            startup,
            shutdown,
            generation * self.variable_cost_per_mwh,
            startup * self.startup_cost + shutdown * self.shutdown_cost,
        )
        duration = interval.end - interval.start
        elapsed = state.elapsed + duration if state.on == on else duration
        return action, ThermalState(on, output, elapsed, interval.end)

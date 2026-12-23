"""Reconcile a half-hour battery optimum from the installed public API."""

from datetime import UTC, datetime, timedelta
from math import isclose

from lconrg import (
    Battery,
    BatteryState,
    DispatchInterval,
    perfect_foresight_dispatch,
)


def main() -> None:
    """Check asymmetric conversion, export limits and separate terminal value."""
    start = datetime(2030, 1, 1, tzinfo=UTC)
    half_hour = timedelta(minutes=30)
    delivery = (
        DispatchInterval(start, start + half_hour, start),
        DispatchInterval(start + half_hour, start + 2 * half_hour, start + half_hour),
    )
    prices = (8, 40)
    battery = Battery(
        import_limit_mw=2,
        export_limit_mw=0.6,
        charge_efficiency=0.8,
        discharge_efficiency=0.75,
        terminal_value_per_mwh=20,
    )
    result = perfect_foresight_dispatch(
        delivery,
        {
            period.start: {"power_price_per_mwh": price}
            for period, price in zip(delivery, prices, strict=True)
        },
        initial_state=BatteryState(0, 1),
        model=battery,
    )
    if result.termination != "optimal":
        raise RuntimeError(result.attempts[-1].message)
    first, second = result.steps
    cash = first.action.margin(power_price_per_mwh=8) + second.action.margin(
        power_price_per_mwh=40
    )
    value = battery.terminal_value(second.end_state)
    for actual, expected in (
        (first.action.import_mwh, 1),
        (first.end_state.stored_mwh, 0.8),
        (second.action.export_mwh, 0.3),
        (second.end_state.stored_mwh, 0.4),
        (cash, 4),
        (value, 8),
    ):
        if not isclose(actual, expected, abs_tol=1e-8, rel_tol=0):
            raise AssertionError(f"Expected {expected}, obtained {actual}")
    print(
        f"Grid cash £{cash:.2f}, terminal value £{value:.2f}, total £{cash + value:.2f}"
    )


if __name__ == "__main__":
    main()

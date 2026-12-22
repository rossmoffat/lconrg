from datetime import date
from fractions import Fraction
from pathlib import Path
from runpy import run_path

import pytest

from lconrg import (
    CashAccount,
    FinancePeriod,
    FinanceReserve,
    ReserveRequirement,
    WorkoutFacility,
    WorkoutPeriod,
    WorkoutPolicy,
    WorkoutService,
    WorkoutWriteDown,
    calculate_debt_workout,
)

CASH = CashAccount("project", "operations", "EUR")
RESERVE = CashAccount("project", "reserve", "EUR")
POLICY = WorkoutPolicy(12_000, 1)
FACILITIES = (
    WorkoutFacility("junior", "junior", 1, 200),
    WorkoutFacility("senior", "senior", 1, 500),
)
SERVICE = (WorkoutService("junior", principal_minor=150), WorkoutService("senior"))


def test_worked_reference():
    example = Path(__file__).resolve().parents[1] / "docs/examples/debt/debt_workout.py"
    run_path(str(example), run_name="__main__")


def test_recovery_cannot_redraw_depleted_reserve():
    periods = tuple(
        WorkoutPeriod(
            FinancePeriod(date(2027, 1, day), (ReserveRequirement(RESERVE, 100, 100),)),
            cfads,
            SERVICE,
            recovery_proceeds_minor=proceeds,
        )
        for day, cfads, proceeds in ((1, 20, 0), (2, 0, 100), (3, 0, 350), (4, 0, 140))
    )
    rows = calculate_debt_workout(
        CASH,
        policy=POLICY,
        periods=periods,
        facilities=FACILITIES,
        reserves=(FinanceReserve(RESERVE, 1, 100),),
    )
    assert all(
        r.default_on == periods[0].terms.end and r.distribution_locked for r in rows
    )
    assert [r.reserves[0].balance.closing_minor for r in rows] == [100, 0, 0, 0]
    assert [r.facilities[0].paid_from_reserves_minor for r in rows] == [0, 100, 0, 0]
    assert [r.facilities[0].closing_principal_due_minor for r in rows] == [
        500,
        300,
        0,
        0,
    ]
    assert [r.facilities[1].closing_principal_due_minor for r in rows] == [
        180,
        180,
        130,
        0,
    ]
    assert rows[-1].cash.closing_minor == 10


def test_coverage_lock_preserves_sweep_and_does_not_default():
    periods = (
        WorkoutPeriod(
            FinancePeriod(
                date(2027, 1, 1),
                distribution_request_minor=8,
                distribution_limit_minor=8,
            ),
            11,
            (WorkoutService("senior", principal_minor=10),),
        ),
        WorkoutPeriod(
            FinancePeriod(date(2027, 2, 1)),
            10,
            (WorkoutService("senior", principal_minor=100),),
        ),
        WorkoutPeriod(
            FinancePeriod(date(2027, 3, 1)), 0, (WorkoutService("senior", 500, 100),)
        ),
    )
    first, second, final = calculate_debt_workout(
        CASH,
        policy=WorkoutPolicy(12_000, 1, 10_000),
        periods=periods,
        facilities=(WorkoutFacility("senior", "senior", 1, 21),),
    )
    assert first.dscr == Fraction(11, 10)
    assert (
        first.distribution_locked
        and first.default_on is None
        and first.unpaid_periods == 0
    )
    assert first.facilities[0].sweep_minor == 1
    assert second.facilities[0].scheduled_principal_minor == 10
    assert second.facilities[0].closing_principal_minor == 0
    assert final.dscr is None and final.cured


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"recovery_proceeds_minor": 1}, "prior economic default"),
        ({"write_downs": (WorkoutWriteDown("senior", 1),)}, "prior economic default"),
        ({"sponsor_cure_minor": 1}, "pre-cure funding shortfall"),
    ],
)
def test_invalid_financing_event(kwargs, message):
    period = WorkoutPeriod(FinancePeriod(date(2027, 1, 1)), 200, SERVICE, **kwargs)
    with pytest.raises(ValueError, match=message):
        calculate_debt_workout(
            CASH, policy=POLICY, periods=(period,), facilities=FACILITIES
        )


def test_write_down_cannot_exceed_accelerated_balance():
    first = WorkoutPeriod(FinancePeriod(date(2027, 1, 1)), 0, SERVICE)
    second = WorkoutPeriod(
        FinancePeriod(date(2027, 2, 1)),
        0,
        SERVICE,
        write_downs=(WorkoutWriteDown("senior", 501),),
    )
    with pytest.raises(ValueError, match="exceeds the unpaid balance"):
        calculate_debt_workout(
            CASH, policy=POLICY, periods=(first, second), facilities=FACILITIES
        )

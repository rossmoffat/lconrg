import json
from dataclasses import FrozenInstanceError, replace
from datetime import date
from fractions import Fraction

import pytest

from lconrg import (
    CashAccount,
    DebtSizingAdjustment,
    FinancePeriod,
    FinanceReserve,
    FinancingCashPeriod,
    FrozenFinancing,
    FxQuote,
    ReserveRequirement,
    WorkoutPolicy,
    freeze_financing,
    replay_financing,
    size_debt,
)

_CLOSE = date(2024, 2, 29)
_FIRST = date(2025, 2, 28)
_MATURITY = date(2026, 2, 28)
_FOLLOW_UP = date(2027, 7, 15)
_PROJECT = CashAccount("plant", "operating", "GBP")
_RESERVE = CashAccount("plant", "reserve", "GBP")


def _sizing():
    return size_debt(
        [144, 132],
        tenor=2,
        annual_rate=0.10,
        target_dscr=1.20,
        minimum_dscr=1.20,
        eligible_cost=400,
        gearing_cap=0.50,
    )


def _period(end):
    return FinancePeriod(end, (ReserveRequirement(_RESERVE, 100, 100),))


def _freeze(**overrides):
    settings = {
        "account": _PROJECT,
        "operating_currency": "GBP",
        "closes_on": _CLOSE,
        "periods": [_period(_FIRST), _period(_MATURITY)],
        "policy": WorkoutPolicy(11_000, 2, sweep_bps=5_000),
        "facility_id": "senior",
        "initial_coupon_bps": 1_000,
        "reset_dates": (_FIRST,),
        "reserves": [FinanceReserve(_RESERVE, 0, 100)],
        "follow_up_periods": [_period(_FOLLOW_UP)],
    }
    sizing = overrides.pop("sizing", None)
    return freeze_financing(sizing or _sizing(), **(settings | overrides))


def test_financial_close_is_immutable_and_round_trips():
    closes = [_period(_FIRST), _period(_MATURITY)]
    resets = [_FIRST]
    terms = _freeze(periods=closes, reset_dates=resets)
    closes.clear()
    resets.clear()
    restored = FrozenFinancing.from_json(terms.to_json())
    assert restored == terms
    assert restored.to_json() == terms.to_json()
    assert restored.committed_principal_minor == 200
    assert restored.scheduled_principal_minor == (100, 100)
    assert restored.maturity == _MATURITY
    assert restored.reset_dates == (_FIRST,)
    with pytest.raises(FrozenInstanceError):
        terms.committed_principal_minor = 201
    with pytest.raises(ValueError, match="duplicate"):
        FrozenFinancing.from_json(
            terms.to_json().replace('"version": 1', '"version": 1, "version": 1')
        )


@pytest.mark.parametrize(
    "path",
    [
        ("account", "currency"),
        ("policy", "sweep_bps"),
        ("periods", 0, "distribution_cash_floor_minor"),
        ("periods", 0, "reserves", 0, "draw_limit_minor"),
        ("reserves", 0, "opening_minor"),
    ],
)
def test_financial_close_json_rejects_missing_nested_commitments(path):
    document = json.loads(_freeze().to_json())
    nested = document
    for part in path[:-1]:
        nested = nested[part]
    del nested[path[-1]]
    with pytest.raises(ValueError, match="JSON fields"):
        FrozenFinancing.from_json(json.dumps(document))


@pytest.mark.parametrize(
    ("change", "error"),
    [({"version": 2}, "version"), ({"scheduled_principal_minor": {}}, "array")],
)
def test_financial_close_json_requires_current_version_and_array_shapes(change, error):
    document = json.loads(_freeze().to_json()) | change
    with pytest.raises(ValueError, match=error):
        FrozenFinancing.from_json(json.dumps(document))


@pytest.mark.parametrize(
    ("cash", "dscr", "cost", "gearing", "commitment", "principal", "ratios"),
    [
        ([1, 2, 3], 1.2, 4, 0.5, 2, (0, 1, 1), [None, 2, 3]),
        ([2, 4, 3], 1.6, 6, 0.5, 3, (0, 2, 1), [None, 2, 3]),
        ([3, 2, 3], 1.5, 100, 1, 5, (2, 1, 2), [Fraction(3, 2), 2, Fraction(3, 2)]),
    ],
)
def test_contract_rounding_sums_the_reported_principal_before_flooring(
    cash, dscr, cost, gearing, commitment, principal, ratios
):
    sizing = size_debt(
        cash,
        tenor=3,
        annual_rate=0.0,
        target_dscr=dscr,
        minimum_dscr=dscr,
        eligible_cost=cost,
        gearing_cap=gearing,
    )
    dates = [date(year, 2, 28) for year in (2025, 2026, 2027)]
    terms = freeze_financing(
        sizing,
        account=_PROJECT,
        operating_currency="GBP",
        closes_on=_CLOSE,
        periods=[FinancePeriod(day) for day in dates],
        policy=WorkoutPolicy(int(dscr * 10_000), 2),
        facility_id="senior",
        initial_coupon_bps=0,
    )
    assert terms.committed_principal_minor == commitment
    assert terms.scheduled_principal_minor == principal
    result = replay_financing(
        terms,
        cash_path=[
            FinancingCashPeriod(day, amount)
            for day, amount in zip(dates, cash, strict=True)
        ],
    )
    assert [row.workout.dscr for row in result.periods] == ratios
    assert result.constraints_passed


def test_replay_resets_after_close_and_reserves_support_payment_but_not_coverage():
    terms = _freeze()
    result = replay_financing(
        terms,
        cash_path=[
            FinancingCashPeriod(_FIRST, 23),
            FinancingCashPeriod(_MATURITY, 220),
            FinancingCashPeriod(_FOLLOW_UP, 0),
        ],
        rate_fixings_bps={_FIRST: 1_500},
    )
    first, second, follow = result.periods
    assert [row.coupon_bps for row in result.periods] == [1_000, 1_500, 0]
    assert result.terms.committed_principal_minor == 200
    assert result.terms.scheduled_principal_minor == (100, 100)
    assert first.workout.facilities[0].scheduled_interest_minor == 20
    assert first.workout.facilities[0].paid_from_reserves_minor == 97
    assert first.workout.reserves[0].balance.closing_minor == 3
    assert first.workout.dscr == Fraction(23, 120)
    assert first.cash_interest_limit_minor == Fraction(115, 6)
    assert first.cash_interest_passed is False
    assert first.sizing_dscr_passed is False
    assert first.workout.covenant_breach and not first.reserve_funded
    assert first.service_current
    assert second.workout.facilities[0].scheduled_interest_minor == 15
    assert second.workout.reserves[0].balance.closing_minor == 100
    assert second.workout.cured
    assert follow.workout.dscr is None
    assert follow.cash_interest_passed is None and follow.sizing_dscr_passed is None
    assert result.paid_at_maturity and result.gearing_passed
    assert result.default_on is None and not result.constraints_passed


def test_signed_foreign_cash_default_and_post_maturity_recovery():
    terms = _freeze(operating_currency="EUR")
    result = replay_financing(
        terms,
        cash_path=[
            FinancingCashPeriod(_FIRST, -1, FxQuote(_FIRST, "EUR", "GBP", 0.5)),
            FinancingCashPeriod(_MATURITY, 0, FxQuote(_MATURITY, "EUR", "GBP", 0.5)),
            FinancingCashPeriod(
                _FOLLOW_UP,
                0,
                FxQuote(_FOLLOW_UP, "EUR", "GBP", 0.5),
                recovery_proceeds_minor=200,
            ),
        ],
        rate_fixings_bps={_FIRST: 1_500},
    )
    first, second, follow = (row.workout for row in result.periods)
    assert first.cfads_minor == -1
    assert first.facilities[0].paid_from_reserves_minor == 100
    assert first.reserves[0].balance.closing_minor == 0
    assert second.facilities[0].paid_from_reserves_minor == 0
    assert second.facilities[0].closing_principal_due_minor == 120
    assert second.facilities[0].closing_interest_due_minor == 18
    assert result.default_on == _MATURITY and not result.paid_at_maturity
    assert follow.facilities[0].scheduled_interest_minor == 0
    assert follow.facilities[0].scheduled_principal_minor == 0
    assert follow.facilities[0].closing_principal_minor == 0
    assert follow.reserves[0].balance.closing_minor == 0
    assert follow.cash.closing_minor == 61
    assert not result.constraints_passed


def test_rejects_unfunded_sizing_mismatched_coupon_and_reserve_feedback():
    sizing = _sizing()
    with pytest.raises(ValueError, match="successful"):
        _freeze(sizing=replace(sizing, status="infeasible"))
    with pytest.raises(ValueError, match="sizing rate"):
        _freeze(initial_coupon_bps=1_001)
    periods = (
        replace(sizing.periods[0], adjustment=DebtSizingAdjustment(reserve_cash=-1)),
        sizing.periods[1],
    )
    with pytest.raises(ValueError, match="Reserve feedback"):
        _freeze(sizing=replace(sizing, periods=periods))
    malformed = (replace(sizing.periods[0], service=121), sizing.periods[1])
    with pytest.raises(ValueError, match="must reconcile"):
        _freeze(sizing=replace(sizing, periods=malformed))
    with pytest.raises(ValueError, match="gearing limit"):
        _freeze(sizing=replace(sizing, gearing_limit=199.9))
    with pytest.raises(ValueError, match="pre-maturity"):
        _freeze(reset_dates=(_MATURITY,))


def test_replay_requires_full_dates_future_fixings_and_direct_fx():
    terms = _freeze(operating_currency="EUR")
    path = [
        FinancingCashPeriod(day, 0, FxQuote(day, "EUR", "GBP", 1))
        for day in [_FIRST, _MATURITY, _FOLLOW_UP]
    ]
    with pytest.raises(ValueError, match="frozen close"):
        replay_financing(terms, cash_path=path[:-1], rate_fixings_bps={_FIRST: 1_000})
    with pytest.raises(ValueError, match="contractual reset"):
        replay_financing(terms, cash_path=path, rate_fixings_bps={_CLOSE: 1_000})
    with pytest.raises(ValueError, match="require a mapping"):
        replay_financing(
            terms, cash_path=path, rate_fixings_bps=[(_FIRST, 1), (_FIRST, 2)]
        )
    with pytest.raises(ValueError, match="nonnegative"):
        replay_financing(terms, cash_path=path, rate_fixings_bps={_FIRST: -1})
    path[0] = replace(path[0], fx_quote=FxQuote(_FIRST, "GBP", "EUR", 1))
    with pytest.raises(ValueError, match="direct"):
        replay_financing(terms, cash_path=path, rate_fixings_bps={_FIRST: 1_000})

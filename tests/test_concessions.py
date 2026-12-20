import json
from dataclasses import asdict, replace
from datetime import date, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import ConcessionPeriod, ConcessionTerms, settle_concession
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/concessions/water-service.json"
TERMS = ConcessionTerms("water", "Synthetic contract", "EUR", "m3/day", "m3")
MONTH = ConcessionPeriod(date(2028, 6, 1), date(2028, 7, 1), date(2028, 6, 30), 0, 0, 0)
COMPONENTS = (
    "capacity_payment",
    "availability_deduction",
    "tariff",
    "take_or_pay",
    "delivery_penalty",
)


def test_water_service_reference_and_cli():
    request = json.loads(SAMPLE.read_bytes())
    terms = ConcessionTerms(**request["terms"])
    periods = []
    for row in request["periods"]:
        for key in ("start_date", "end_date", "payment_date"):
            row[key] = date.fromisoformat(row[key])
        periods.append(ConcessionPeriod(**row))
    result = settle_concession(terms, periods)
    june, july = result.periods
    assert result.terms == terms
    assert (june.period, july.period) == tuple(periods)
    assert (june.accrual_date, july.accrual_date) == (
        date(2028, 6, 30),
        date(2028, 7, 31),
    )
    assert (june.period.payment_date, july.period.payment_date) == (
        date(2028, 7, 15),
        date(2028, 9, 10),
    )
    assert (june.effective_minimum_volume, july.effective_minimum_volume) == (800, 1000)
    for row in (june, july):
        assert tuple(line.component for line in row.lines) == COMPONENTS
        assert [line.unit for line in row.lines] == ["m3/day"] * 2 + ["m3"] * 3
    assert [line.quantity for line in june.lines] == [100, 40, 700, 100, 150]
    assert [line.quantity for line in july.lines] == [100, 0, 1100, 0, 0]
    assert [line.rate for line in june.lines] == [12, -9, 2.5, 2.5, -4]
    assert [line.uncapped_amount for line in june.lines] == [
        1200,
        -360,
        1750,
        250,
        -600,
    ]
    assert [line.amount for line in june.lines] == [1200, -250, 1750, 250, -450]
    assert [line.amount for line in july.lines] == [1200, 0, 2750, 0, 0]
    assert (june.net_amount, july.net_amount) == (2500, 3950)
    assert [row.month for row in result.months] == [
        date(2028, n, 1) for n in range(6, 10)
    ]
    assert [row.delivered_volume for row in result.months] == [700, 1100, 0, 0]
    assert [row.accrued_amount for row in result.months] == [2500, 3950, 0, 0]
    assert [row.cash_amount for row in result.months] == [0, 2500, 0, 3950]

    outcome = CliRunner().invoke(main, ["settle-concession", str(SAMPLE)])
    assert outcome.exit_code == 0, outcome.output
    assert json.loads(outcome.output) == json.loads(
        json.dumps(asdict(result), default=date.isoformat)
    )


@pytest.mark.parametrize(
    ("deduction_cap", "penalty_cap", "deduction", "penalty"),
    [(None, None, -18, -12), (0, 0, 0, 0), (18, 12, -18, -12), (10, 5, -10, -5)],
)
def test_zero_delivery_independent_caps_and_negative_cash(
    deduction_cap, penalty_cap, deduction, penalty
):
    month = replace(
        MONTH,
        contracted_capacity=2,
        deduction_rate=9,
        deduction_cap=deduction_cap,
        minimum_volume=4,
        minimum_relief_volume=4,
        delivery_target=3,
        penalty_rate=4,
        penalty_cap=penalty_cap,
        tariff_rate=2,
    )
    result = settle_concession(TERMS, (month,))
    (row,) = result.periods
    assert row.effective_minimum_volume == 0
    assert [line.amount for line in row.lines] == [0, deduction, 0, 0, penalty]
    assert row.net_amount == deduction + penalty
    (cash,) = result.months
    assert cash.cash_amount == cash.accrued_amount == row.net_amount


def test_fractional_volume_at_minimum_and_target_and_additive_month():
    left = replace(
        MONTH,
        end_date=date(2028, 6, 16),
        delivered_volume=0.125,
        minimum_volume=0.125,
        delivery_target=0.125,
        tariff_rate=1.3,
    )
    right = replace(left, start_date=left.end_date, end_date=MONTH.end_date)
    result = settle_concession(TERMS, (left, right))
    for row in result.periods:
        assert row.lines[3].quantity == row.lines[4].quantity == 0
    assert result.months[0].delivered_volume == 0.25
    assert result.months[0].accrued_amount == pytest.approx(0.325, rel=1e-12, abs=1e-9)
    assert result.months[0].cash_amount == result.months[0].accrued_amount


def test_irregular_period_and_cash_paid_before_earlier_periods():
    first = replace(MONTH, end_date=date(2028, 7, 5), payment_date=date(2028, 9, 1))
    second = ConcessionPeriod(
        first.end_date,
        date(2028, 7, 9),
        date(2028, 7, 8),
        contracted_capacity=0,
        available_capacity=0,
        delivered_volume=1,
        tariff_rate=2,
    )
    result = settle_concession(TERMS, (first, second))
    assert [row.accrual_date for row in result.periods] == [
        date(2028, 7, 4),
        date(2028, 7, 8),
    ]
    assert [row.accrued_amount for row in result.months] == [0, 2, 0, 0]
    assert [row.cash_amount for row in result.months] == [0, 2, 0, 0]


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"start_date": datetime(2028, 6, 1)}, "date without a time"),
        ({"end_date": MONTH.start_date}, "must be after"),
        ({"payment_date": MONTH.start_date}, "cannot precede"),
        ({"contracted_capacity": -1}, "nonnegative"),
        ({"available_capacity": 1}, "cannot exceed contracted capacity"),
        ({"minimum_relief_volume": 1}, "cannot exceed minimum volume"),
        ({"capacity_rate": True}, "finite number"),
        ({"penalty_rate": float("inf")}, "finite number"),
        ({"tariff_rate": -1}, "nonnegative"),
        ({"delivered_volume": float("nan")}, "finite number"),
        ({"deduction_cap": -1}, "nonnegative"),
        ({"penalty_cap": "5"}, "finite number"),
        ({"delivered_volume": 1e308, "tariff_rate": 10}, "tariff amount"),
        (
            {
                "delivered_volume": 1e308,
                "delivery_target": 0,
                "tariff_rate": 1,
                "contracted_capacity": 1e308,
                "capacity_rate": 1,
            },
            "Settlement total",
        ),
    ],
)
def test_invalid_periods(changes, error):
    with pytest.raises(ValueError, match=error):
        settle_concession(TERMS, (replace(MONTH, **changes),))


@pytest.mark.parametrize(
    ("changes", "error"),
    [({"currency": "GBX"}, "Currency"), ({"volume_unit": " "}, "volume_unit")],
)
def test_invalid_terms(changes, error):
    with pytest.raises(ValueError, match=error):
        settle_concession(replace(TERMS, **changes), (MONTH,))


@pytest.mark.parametrize(
    "following_start", [date(2028, 6, 1), date(2028, 6, 30), date(2028, 7, 2)]
)
def test_rejects_duplicate_overlapping_or_gapped_periods(following_start):
    following = replace(
        MONTH,
        start_date=following_start,
        end_date=date(2028, 8, 1),
        payment_date=date(2028, 8, 1),
    )
    with pytest.raises(ValueError, match="ordered and contiguous"):
        settle_concession(TERMS, (MONTH, following))


def test_rejects_empty_periods():
    with pytest.raises(ValueError, match="at least one"):
        settle_concession(TERMS, [])


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"schema_version": True}, "schema_version"),
        ({"market_prices": []}, "Unexpected fields"),
        ({"periods": {}}, "JSON array"),
        ({"terms": []}, "JSON object"),
        (
            {
                "periods": [
                    {
                        "start_date": "2028-06-01",
                        "end_date": "2028-07-01",
                        "payment_date": "2028-07-15",
                        "contracted_capacity": 100,
                        "available_capacity": 60,
                    }
                ]
            },
            "delivered_volume",
        ),
        ({"periods": [{"start_date": "20280601"}]}, "YYYY-MM-DD"),
    ],
)
def test_cli_rejects_invalid_json_request(tmp_path, changes, error):
    request = json.loads(SAMPLE.read_bytes()) | changes
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(request))
    outcome = CliRunner().invoke(main, ["settle-concession", str(path)])
    assert outcome.exit_code == 1
    assert error in outcome.output


def test_cli_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}')
    outcome = CliRunner().invoke(main, ["settle-concession", str(path)])
    assert outcome.exit_code == 1
    assert "Repeated JSON key" in outcome.output

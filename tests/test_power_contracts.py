"""Independent power settlement references and input boundary regressions."""

import json
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, timedelta

import pytest
from click.testing import CliRunner

from lconrg import (
    MeteredInterval,
    PowerContract,
    PowerContractInterval,
    settle_metered_intervals,
    settle_power_contracts,
)
from lconrg.cli import main
from samples.power_settlement import inputs, json_request

TOLERANCE = {"abs": 1e-9, "rel": 1e-12}
HOUR = timedelta(hours=1)


def test_independent_contract_reconciliation(tmp_path):
    observations, contracts, terms, options = inputs()
    result = settle_power_contracts(observations, contracts, terms, **options)
    rows = result.intervals[22:28]
    assert [row.merchant_mwh for row in rows] == pytest.approx(
        [0, 1.5, 0.5, 0, 0, 3], **TOLERANCE
    )
    assert [tuple(a.allocated_mwh for a in row.allocations) for row in rows] == [
        (2, 2),
        (2, 2.5),
        (0, 0.5),
        (1,),
        (0,),
        (),
    ]
    assert [row.allocations[0].shortfall_mwh for row in rows[:5]] == [0, 0, 0, 1, 2]
    assert [row.allocations[0].price_per_mwh for row in rows[:5]] == [
        52,
        52,
        55,
        55,
        55,
    ]
    assert rows[2].allocations[0].suspended and rows[2].allocations[1].suspended
    assert rows[0].allocations[0].index_month == date(2023, 12, 1)
    assert rows[3].allocations[0].index_month == date(2024, 1, 1)

    order = ("ppa_sale", "ppa_shortfall", "cfd_sale", "cfd_difference", "merchant_sale")
    expected = [
        (104, 0, 100, 60, 0),
        (104, 0, 150, -25, 90),
        (0, 0, -10, 0, -10),
        (55, -4, 0, 0, 0),
        (0, -8, 0, 0, 0),
        (0, 0, 0, 0, 75),
    ]
    for row, amounts in zip(rows, expected, strict=True):
        values = {line.component: line.amount for line in row.lines}
        assert tuple(values.get(component, 0) for component in order) == pytest.approx(
            amounts, **TOLERANCE
        )
        assert sum(
            line.quantity_mwh for line in row.lines if line.component.endswith("_sale")
        ) == pytest.approx(row.energy_mwh, **TOLERANCE)
    assert [m.month_start for m in result.months] == [
        date(2024, month, 1) for month in (1, 2, 3)
    ]
    assert [m.energy_mwh for m in result.months] == pytest.approx(
        [10, 5, 0], **TOLERANCE
    )
    assert [m.accrued_revenue for m in result.months] == pytest.approx(
        [583, 98, 0], **TOLERANCE
    )
    assert [m.settled_cash for m in result.months] == pytest.approx(
        [0, 603, 78], **TOLERANCE
    )

    request = tmp_path / "power.json"
    request.write_text(json_request())
    outcome = CliRunner().invoke(main, ["settle-power", str(request)])
    assert outcome.exit_code == 0, outcome.output
    assert json.loads(outcome.output) == json.loads(
        json.dumps(asdict(result), default=lambda value: value.isoformat())
    )


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("overallocated", "over-allocate"),
        ("contract gap", "Missing contract observation"),
        ("meter gap", "Missing observation"),
        ("eligibility gap", "Missing eligible energy"),
        ("off-grid", "align to the UTC meter grid"),
        ("after expiry", "outside active metered coverage"),
        ("index gap", "missing price index month 2024-01-01"),
        ("bad payment", "cannot precede"),
        ("duplicate", "Duplicate contract observation"),
    ],
)
def test_reject_invalid_observations(mutation, error):
    observations, contracts, terms, options = inputs()
    if mutation == "overallocated":
        contracts[1] = replace(contracts[1], production_share=0.51)
    elif mutation == "contract gap":
        terms.pop(0)
    elif mutation == "meter gap":
        observations.pop(22)
    elif mutation == "eligibility gap":
        del options["eligible_energy"][observations[22].start_utc]
    elif mutation == "off-grid":
        contracts[0] = replace(contracts[0], end_utc=contracts[0].end_utc - HOUR / 2)
    elif mutation == "after expiry":
        terms.append(replace(terms[-1], start_utc=contracts[0].end_utc))
    elif mutation == "index gap":
        contracts[0] = replace(
            contracts[0],
            index=replace(contracts[0].index, levels={date(2023, 12, 1): 100}),
        )
    elif mutation == "bad payment":
        terms[0] = replace(terms[0], payment_date=date(2024, 1, 30))
    elif mutation == "duplicate":
        terms.append(terms[0])
    with pytest.raises(ValueError, match=error):
        settle_power_contracts(observations, contracts, terms, **options)


def test_requires_contract_reference_and_adequate_meter_resolution():
    observations, contracts, terms, options = inputs()
    with pytest.raises(ValueError, match="resolution is inadequate"):
        settle_power_contracts(
            observations,
            contracts,
            terms,
            **(options | {"pricing_resolution_minutes": 30}),
        )
    terms[1] = replace(terms[1], reference_price_per_mwh=None)
    with pytest.raises(ValueError, match="reference price is required"):
        settle_power_contracts(observations, contracts, terms, **options)


@pytest.mark.parametrize(("calendar", "currency"), [("GB", "GBP"), ("IE", "EUR")])
@pytest.mark.parametrize(
    ("day", "length"), [(date(2024, 3, 31), 23), (date(2024, 10, 27), 25)]
)
def test_merchant_only_matches_meter_in_both_clock_changes(
    calendar, currency, day, length
):
    start = datetime.combine(day, datetime.min.time(), UTC)
    if length == 25:
        start -= HOUR
    payment = date(2024, 12, 15)
    observations = [
        MeteredInterval(
            start + i * HOUR, start + (i + 1) * HOUR, 500, 40 if i else -20, payment
        )
        for i in range(length)
    ]
    options = dict(
        first_day=day,
        end_day=day + timedelta(days=1),
        calendar=calendar,
        currency=currency,
        energy_unit="kWh",
        interval_minutes=60,
        pricing_resolution_minutes=60,
    )
    result = settle_power_contracts(observations, [], [], **options)
    legacy = settle_metered_intervals(observations, **options)
    assert result.months == legacy.months
    assert len(result.intervals) == length
    assert result.months[0].energy_mwh == length / 2
    assert result.months[-1].settled_cash == 20 * (length - 1) - 10


def test_price_rule_zero_distinguishes_negative_and_nonpositive():
    observations, contracts, terms, options = inputs()
    terms[4] = replace(terms[4], reference_price_per_mwh=0)
    with pytest.raises(ValueError, match="over-allocate"):
        settle_power_contracts(observations, contracts, terms, **options)
    contracts[0] = replace(contracts[0], negative_price_rule="nonpositive")
    result = settle_power_contracts(observations, contracts, terms, **options)
    assert result.intervals[24].allocations[0].suspended


def test_small_roundoff_is_allowed_but_extra_volume_is_rejected():
    observations, contracts, terms, options = inputs()
    observations[22] = replace(observations[22], energy=0.3)
    options["eligible_energy"][observations[22].start_utc] = 0.3
    contract = replace(contracts[0], fixed_mwh=0.1, end_utc=observations[22].end_utc)
    second = replace(contract, contract_id="second", fixed_mwh=0.2)
    terms = [terms[0], replace(terms[0], contract_id="second")]
    result = settle_power_contracts(observations, [contract, second], terms, **options)
    assert result.intervals[22].merchant_mwh == 0
    with pytest.raises(ValueError, match="over-allocate"):
        settle_power_contracts(
            observations,
            [contract, replace(second, fixed_mwh=0.2000000000000002)],
            terms,
            **options,
        )


def test_gb_ar6_intermittent_conditions():
    observations, _, _, options = inputs()
    start = observations[22].start_utc
    cfd = PowerContract(
        "ar6",
        "cfd",
        start,
        observations[24].end_utc,
        65,
        "DESNZ AR6 Part 5B",
        production_share=1,
        difference_rule="gb-ar6-intermittent-2024-03-13",
    )
    terms = [
        PowerContractInterval(
            "ar6", row.start_utc, date(2024, 4, 1), ref, effective_strike_per_mwh=70
        )
        for row, ref in zip(observations[22:25], [-1, 0, 80], strict=True)
    ]
    result = settle_power_contracts(observations, [cfd], terms, **options)
    amounts = [[line.amount for line in row.lines] for row in result.intervals[22:25]]
    assert amounts == [[200, 0, 0], [300, 350, 60], [-20, -10, 0]]
    assert result.months[-1].settled_cash == 340
    with pytest.raises(ValueError, match="resolved eligible energy"):
        settle_power_contracts(
            observations, [cfd], terms, **(options | {"eligible_energy": None})
        )
    with pytest.raises(ValueError, match="applicable calendar"):
        settle_power_contracts(
            observations, [cfd], terms, **(options | {"calendar": "IE"})
        )


def test_ie_ress3_support_gate_retains_an_adverse_difference():
    observations, _, _, options = inputs()
    options.update(calendar="IE", currency="EUR")
    cfd = PowerContract(
        "ress3",
        "cfd",
        observations[22].start_utc,
        observations[25].end_utc,
        70,
        "RESS 3 revision 1, 5.2.6",
        production_share=1,
        difference_rule="ie-ress3-rev1-2023-08",
    )
    terms = [
        PowerContractInterval(
            "ress3",
            row.start_utc,
            date(2024, 4, 1),
            40,
            effective_strike_per_mwh=75,
            day_ahead_price_per_mwh=dam,
            dispatch_compliant=compliant,
        )
        for row, (dam, compliant) in zip(
            observations[22:26],
            [(-1, True), (0, True), (-1, False), (1, False)],
            strict=True,
        )
    ]
    result = settle_power_contracts(observations, [cfd], terms, **options)
    assert result.currency == "EUR"
    assert [row.lines[1].amount for row in result.intervals[22:26]] == [0, 175, 0, 0]
    assert result.months[-1].settled_cash == 175
    adverse = [replace(term, reference_price_per_mwh=80) for term in terms]
    result = settle_power_contracts(observations, [cfd], adverse, **options)
    assert [row.lines[1].amount for row in result.intervals[22:26]] == [
        -20,
        -25,
        -5,
        -5,
    ]
    assert result.months[-1].settled_cash == -55
    terms[0] = replace(terms[0], dispatch_compliant=None)
    with pytest.raises(ValueError, match="dispatch compliance"):
        settle_power_contracts(observations, [cfd], terms, **options)


def test_pay_as_produced_ppa_and_fixed_cfd_shortfall():
    observations, contracts, terms, options = inputs()
    ppa = replace(
        contracts[0],
        fixed_mwh=None,
        production_share=0.5,
        shortfall_cost_per_mwh=None,
        end_utc=observations[23].start_utc,
    )
    cfd = replace(
        contracts[1],
        fixed_mwh=2,
        production_share=None,
        start_utc=observations[25].start_utc,
        end_utc=observations[26].end_utc,
    )
    terms = [terms[0]] + [
        replace(terms[1], start_utc=row.start_utc) for row in observations[25:27]
    ]
    result = settle_power_contracts(observations, [ppa, cfd], terms, **options)
    first = result.intervals[22]
    assert [line.amount for line in first.lines] == [104, 100]
    partial, zero = result.intervals[25:27]
    assert [
        partial.allocations[0].shortfall_mwh,
        zero.allocations[0].shortfall_mwh,
    ] == [1, 2]
    assert [line.amount for line in partial.lines] == [30, 30, 0]
    assert all(line.amount == 0 for line in zero.lines)


@pytest.mark.parametrize(
    "content", ['{"schema_version":1,"schema_version":1}', '{"schema_version":true}']
)
def test_cli_rejects_invalid_request(tmp_path, content):
    request = tmp_path / "power.json"
    request.write_text(content)
    outcome = CliRunner().invoke(main, ["settle-power", str(request)])
    assert outcome.exit_code == 1
    assert "Could not settle power" in outcome.output

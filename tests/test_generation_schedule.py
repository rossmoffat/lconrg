"""External schedule acceptance cases exercised through the Python API and CLI."""

import json
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, timedelta

import pytest
from click.testing import CliRunner

from lconrg import (
    PowerContract,
    PowerContractInterval,
    ScheduleInterval,
    StorageSchedule,
    settle_generation_schedule,
    settle_power_contracts,
)
from lconrg.cli import main
from samples.generation_schedule import reference_schedule, request_json

TOLERANCE = {"abs": 1e-9, "rel": 1e-12}


def test_independent_hybrid_reconciliation(tmp_path):
    options, rows, battery = reference_schedule()
    result = settle_generation_schedule(iter(rows), (battery,), **options)
    a, b, c = result.intervals[:3]
    assert len(result.intervals) == 48
    assert [
        (line.resource_mwh, line.available_mwh, line.curtailed_mwh, line.generation_mwh)
        for line in a.renewables
    ][0] == pytest.approx((6, 5.4, 1.4, 4), **TOLERANCE)
    assert (
        a.renewables[1].resource_mwh,
        a.renewables[1].available_mwh,
        a.renewables[1].curtailed_mwh,
        a.renewables[1].generation_mwh,
    ) == pytest.approx((2, 1.9, 0.4, 1.5), **TOLERANCE)
    assert (a.thermal[0].fuel_mwh_th, c.thermal[0].fuel_mwh_th) == pytest.approx(
        (7.5, 2.5)
    )
    assert (
        a.thermal[0].emissions_tco2e,
        c.thermal[0].emissions_tco2e,
    ) == pytest.approx((1.5, 0.5), **TOLERANCE)
    assert [row.grid_export_mwh for row in (a, b, c)] == pytest.approx(
        [3.5, 2.4, 0], **TOLERANCE
    )
    assert [row.grid_import_mwh for row in (a, b, c)] == pytest.approx(
        [0, 0, 2], **TOLERANCE
    )
    assert [row.storage[0].closing_soc_mwh for row in (a, b, c)] == pytest.approx(
        [6, 3, 5.4], **TOLERANCE
    )
    losses = [
        row.storage[0].charge_loss_mwh + row.storage[0].discharge_loss_mwh
        for row in (a, b, c)
    ]
    assert losses == pytest.approx([1, 0.6, 0.6], **TOLERANCE)
    assert result.intervals[-1].storage[0].closing_soc_mwh == pytest.approx(
        5.4, **TOLERANCE
    )
    supplies = sum(row.generation_mwh + row.grid_import_mwh for row in result.intervals)
    uses = sum(row.grid_export_mwh for row in result.intervals) + 3.4 + sum(losses)
    assert supplies == pytest.approx(11.5, **TOLERANCE)
    assert uses == pytest.approx(supplies, **TOLERANCE)
    january, february = result.metered.months
    assert (january.month_start, february.month_start) == (
        date(2027, 1, 1),
        date(2027, 2, 1),
    )
    assert (
        january.energy_mwh,
        january.accrued_revenue,
        january.settled_cash,
    ) == pytest.approx((5.9, 295, 0), **TOLERANCE)
    assert (
        february.energy_mwh,
        february.accrued_revenue,
        february.settled_cash,
    ) == pytest.approx((0, 0, 295), **TOLERANCE)

    request = tmp_path / "schedule.json"
    request.write_text(request_json())
    output = CliRunner().invoke(main, ["settle-schedule", str(request)])
    assert output.exit_code == 0, output.output
    assert json.loads(output.output) == json.loads(
        json.dumps(asdict(result), default=lambda value: value.isoformat())
    )


def test_export_observations_use_existing_contract_ledger_once():
    options, rows, battery = reference_schedule()
    result = settle_generation_schedule(rows, (battery,), **options)
    contract = PowerContract(
        "ppa",
        "ppa",
        rows[0].start_utc,
        rows[0].end_utc,
        99,
        "Synthetic #158",
        fixed_mwh=2,
    )
    terms = [PowerContractInterval("ppa", rows[0].start_utc, rows[0].payment_date)]
    options.pop("import_limit_mw")
    options.pop("export_limit_mw")
    settlement = settle_power_contracts(
        result.export_observations, (contract,), terms, energy_unit="MWh", **options
    )
    assert sum(row.merchant_mwh for row in settlement.intervals) == pytest.approx(
        3.9, **TOLERANCE
    )
    assert sum(row.energy_mwh for row in settlement.intervals) == pytest.approx(
        5.9, **TOLERANCE
    )
    assert settlement.months[-1].settled_cash == pytest.approx(393, **TOLERANCE)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"import_limit_mw": 3.999999}, "Shared connection import"),
        ({"export_limit_mw": 6.999999}, "Shared connection export"),
        ({"import_limit_mw": -1}, "Connection import limit"),
        ({"export_limit_mw": float("inf")}, "Connection export limit"),
        ({"pricing_resolution_minutes": 15}, "resolution is inadequate"),
    ],
)
def test_connection_and_price_boundaries(options, message):
    reference, rows, battery = reference_schedule()
    with pytest.raises(ValueError, match=message):
        settle_generation_schedule(rows, (battery,), **(reference | options))


def test_row_diagnostics():
    options, rows, battery = reference_schedule()
    a, b, c = rows[:3]
    invalid_rows = [
        (
            replace(a, renewables=(replace(a.renewables[0], curtailed_mwh=5.400001),)),
            "curtailment",
        ),
        (replace(a, storage=(replace(a.storage[0], discharge_mwh=1),)), "simultaneous"),
        (
            replace(a, thermal=(replace(a.thermal[0], asset="wind"),)),
            "duplicate generation",
        ),
        (replace(a, storage=a.storage * 2), "duplicate storage flow"),
        (
            replace(a, storage=(replace(a.storage[0], asset="unknown"),)),
            "no storage specification",
        ),
        (
            replace(a, renewables=(replace(a.renewables[0], resource_fraction=1.1),)),
            "Resource fraction",
        ),
        (
            replace(a, thermal=(replace(a.thermal[0], heat_rate_mwh_th_per_mwh=0),)),
            "heat rate must be positive",
        ),
    ]
    for row, message in invalid_rows:
        with pytest.raises(ValueError, match=message):
            settle_generation_schedule((row, *rows[1:]), (battery,), **options)

    for row, message in [
        (
            replace(b, storage=(StorageSchedule("battery", discharge_mwh=4.800001),)),
            "depletion",
        ),
        (c, "Missing observation"),
        (a, "Duplicate or overlap"),
        (replace(b, end_utc=b.end_utc + timedelta(minutes=1)), "declared UTC grid"),
        (replace(b, payment_date=date(2027, 1, 30)), "cannot precede"),
    ]:
        with pytest.raises(ValueError, match=message):
            settle_generation_schedule((a, row, *rows[2:]), (battery,), **options)


def test_battery_diagnostics():
    options, rows, battery = reference_schedule()
    for spec, message in [
        (replace(battery, capacity_mwh=5.9), "state of charge exceeds"),
        (replace(battery, charge_limit_mw=9.999999), "charge power"),
        (replace(battery, charge_efficiency=0), "Charge efficiency"),
    ]:
        with pytest.raises(ValueError, match=message):
            settle_generation_schedule(rows, (spec,), **options)


def test_multiple_batteries_share_import_limit_and_keep_separate_state():
    options, rows, battery = reference_schedule()
    second = replace(battery, asset="second")
    c = replace(
        rows[2], storage=(StorageSchedule("battery", 2), StorageSchedule("second", 1))
    )
    result = settle_generation_schedule(
        (*rows[:2], c, *rows[3:]), (battery, second), **options
    )
    assert result.intervals[2].grid_import_mwh == pytest.approx(2, **TOLERANCE)
    assert [x.closing_soc_mwh for x in result.intervals[2].storage] == pytest.approx(
        (4.6, 2.8), **TOLERANCE
    )
    c = replace(
        c, storage=(StorageSchedule("battery", 2), StorageSchedule("second", 1.001))
    )
    with pytest.raises(ValueError, match="Shared connection import"):
        settle_generation_schedule(
            (*rows[:2], c, *rows[3:]), (battery, second), **options
        )


def test_irish_short_day_and_negative_export_price():
    start = datetime(2027, 3, 28, tzinfo=UTC)
    hour = timedelta(hours=1)
    rows = [
        ScheduleInterval(
            start + i * hour, start + (i + 1) * hour, -10, date(2027, 3, 28)
        )
        for i in range(23)
    ]
    _, reference, _ = reference_schedule()
    rows[0] = replace(rows[0], thermal=reference[0].thermal)
    result = settle_generation_schedule(
        rows,
        first_day=date(2027, 3, 28),
        end_day=date(2027, 3, 29),
        calendar="IE",
        currency="EUR",
        interval_minutes=60,
        pricing_resolution_minutes=60,
        import_limit_mw=0,
        export_limit_mw=3,
    )
    assert len(result.intervals) == 23
    assert result.metered.months[0].settled_cash == -30


def test_cli_rejects_duplicate_json_and_reports_physical_failure(tmp_path):
    request = tmp_path / "schedule.json"
    payload = request_json()
    request.write_text(
        payload.replace(
            '"schema_version": 1,', '"schema_version": 1, "schema_version": 1,', 1
        )
    )
    run = CliRunner().invoke(main, ["settle-schedule", str(request)])
    assert run.exit_code == 1
    assert "Repeated JSON key" in run.output
    request.write_text(
        payload.replace('"import_limit_mw": 4.0', '"import_limit_mw": 3.99', 1)
    )
    run = CliRunner().invoke(main, ["settle-schedule", str(request)])
    assert run.exit_code == 1
    assert "2027-01-31T01:00:00+00:00: Shared connection import" in run.output


def test_storage_can_discharge_exactly_to_empty_across_many_intervals():
    options, reference, battery = reference_schedule()
    battery = replace(battery, capacity_mwh=2, discharge_efficiency=1)
    rows = [
        replace(
            row,
            renewables=(),
            thermal=(),
            storage=(StorageSchedule("battery", discharge_mwh=0.1),) if i < 20 else (),
        )
        for i, row in enumerate(reference)
    ]
    result = settle_generation_schedule(rows, (battery,), **options)
    assert result.intervals[19].storage[0].closing_soc_mwh == 0
    assert result.metered.months[0].energy_mwh == pytest.approx(2, **TOLERANCE)
    rows[20] = replace(
        rows[20], storage=(StorageSchedule("battery", discharge_mwh=1e-12),)
    )
    with pytest.raises(ValueError, match="storage depletion"):
        settle_generation_schedule(rows, (battery,), **options)


def test_rounding_after_repeated_storage_conversion():
    options, reference, battery = reference_schedule()
    battery = replace(
        battery,
        capacity_mwh=2,
        initial_soc_mwh=1,
        charge_efficiency=0.85,
        discharge_efficiency=0.85,
    )
    flows = (
        StorageSchedule("battery", charge_mwh=1),
        StorageSchedule("battery", discharge_mwh=0.7225),
    ) * 23
    flows += (
        StorageSchedule("battery", discharge_mwh=0.85),
        StorageSchedule("battery"),
    )
    rows = [
        replace(row, renewables=(), thermal=(), storage=(flow,))
        for row, flow in zip(reference, flows, strict=True)
    ]
    result = settle_generation_schedule(rows, (battery,), **options)
    assert result.intervals[-1].storage[0].closing_soc_mwh == 0


@pytest.mark.parametrize("charge", [0, 0.1])
def test_connection_limit_after_renewable_subtraction(charge):
    options, reference, battery = reference_schedule()
    wind = replace(reference[0].renewables[0], curtailed_mwh=5.3)
    rows = [replace(row, renewables=(), thermal=(), storage=()) for row in reference]
    rows[0] = replace(
        rows[0],
        renewables=(wind,),
        storage=(StorageSchedule("battery", charge_mwh=charge),),
    )
    options["export_limit_mw"] = 0 if charge else 0.2
    result = settle_generation_schedule(rows, (battery,), **options)
    assert result.intervals[0].grid_export_mwh == pytest.approx(
        0.1 - charge, **TOLERANCE
    )


def test_connection_limit_after_curtailment_across_many_assets():
    options, reference, _ = reference_schedule()
    wind = reference[0].renewables[0]
    renewables = tuple(
        replace(wind, asset=f"wind{i}", curtailed_mwh=5.3) for i in range(10)
    )
    rows = [replace(row, renewables=(), thermal=(), storage=()) for row in reference]
    rows[0] = replace(rows[0], renewables=renewables)
    options["export_limit_mw"] = 2
    result = settle_generation_schedule(rows, **options)
    assert result.intervals[0].grid_export_mwh == pytest.approx(1, **TOLERANCE)

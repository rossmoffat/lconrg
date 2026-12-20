"""Emit the synthetic #158 reference request for lconrg settle-schedule."""

import json
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, timedelta

from lconrg import (
    RenewableSchedule,
    ScheduleInterval,
    StorageSchedule,
    StorageSpec,
    ThermalSchedule,
)


def reference_schedule() -> tuple[dict, tuple[ScheduleInterval, ...], StorageSpec]:
    """Return a GB half-hour day with three dispatched intervals and delayed cash."""
    start = datetime(2027, 1, 31, tzinfo=UTC)
    step = timedelta(minutes=30)
    payment = date(2027, 2, 15)
    rows = [
        ScheduleInterval(start + i * step, start + (i + 1) * step, 50.0, payment)
        for i in range(48)
    ]
    rows[0] = replace(
        rows[0],
        renewables=(
            RenewableSchedule("wind", "wind", 20, 0.6, 0.9, 1.4),
            RenewableSchedule("solar", "solar", 10, 0.4, 0.95, 0.4),
        ),
        thermal=(ThermalSchedule("thermal", 3, 2.5, 0.2),),
        storage=(StorageSchedule("battery", charge_mwh=5),),
    )
    rows[1] = replace(rows[1], storage=(StorageSchedule("battery", discharge_mwh=2.4),))
    rows[2] = replace(
        rows[2],
        thermal=(ThermalSchedule("thermal", 1, 2.5, 0.2),),
        storage=(StorageSchedule("battery", charge_mwh=3),),
    )
    options = {
        "first_day": start.date(),
        "end_day": date(2027, 2, 1),
        "calendar": "GB",
        "currency": "GBP",
        "interval_minutes": 30,
        "pricing_resolution_minutes": 30,
        "import_limit_mw": 4.0,
        "export_limit_mw": 7.0,
    }
    return options, tuple(rows), StorageSpec("battery", 7, 2, 10, 10, 0.8, 0.8)


def request_json() -> str:
    """Serialize the reference request in schema version 1."""
    options, rows, battery = reference_schedule()
    return json.dumps(
        {
            "schema_version": 1,
            **options,
            "intervals": [asdict(row) for row in rows],
            "storage_specs": [asdict(battery)],
        },
        default=lambda value: value.isoformat(),
        indent=2,
    )


if __name__ == "__main__":
    print(request_json())

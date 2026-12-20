"""Decode the versioned external schedule request for the CLI."""

from typing import Any

from ._settlement_json import _date, _object, _records, _timestamp
from .case import load_json_without_duplicates
from .schedules import (
    RenewableSchedule,
    ScheduleInterval,
    ScheduleSettlement,
    StorageSchedule,
    StorageSpec,
    ThermalSchedule,
    settle_generation_schedule,
)


def _interval(row: dict[str, Any]) -> ScheduleInterval:
    row["start_utc"] = _timestamp(row.get("start_utc"))
    row["end_utc"] = _timestamp(row.get("end_utc"))
    row["payment_date"] = _date(row.get("payment_date"))
    for key, model in (
        ("renewables", RenewableSchedule),
        ("thermal", ThermalSchedule),
        ("storage", StorageSchedule),
    ):
        if key in row:
            row[key] = tuple(model(**item) for item in _records(row, key))
    return ScheduleInterval(**row)


def settle_schedule_json(text: str | bytes) -> ScheduleSettlement:
    """Decode a strict schema-version-1 request and call the schedule API."""
    request = _object(load_json_without_duplicates(text), "Schedule request")
    version = request.pop("schema_version", None)
    if type(version) is not int or version != 1:
        raise ValueError("Schedule schema_version must be 1.")
    intervals = [_interval(row) for row in _records(request, "intervals")]
    specs = (
        [StorageSpec(**row) for row in _records(request, "storage_specs")]
        if "storage_specs" in request
        else []
    )
    for key in ("first_day", "end_day"):
        request[key] = _date(request.get(key))
    return settle_generation_schedule(intervals, specs, **request)

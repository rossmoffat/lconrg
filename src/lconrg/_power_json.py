"""Decode the versioned power settlement request for the CLI."""

from datetime import date, datetime
from typing import Any

from .case import load_json_without_duplicates
from .contracts import (
    PowerContract,
    PowerContractInterval,
    PowerPriceIndex,
    PowerSettlement,
    settle_power_contracts,
)
from .metered import MeteredInterval, _utc


def _date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError("Use YYYY-MM-DD for local dates.")
    parsed = date.fromisoformat(value)
    if value != parsed.isoformat():
        raise ValueError("Use YYYY-MM-DD for local dates.")
    return parsed


def _timestamp(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Use an ISO 8601 UTC timestamp.")
    return _utc(datetime.fromisoformat(value), "Timestamp")


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return dict(value)


def _records(request: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = request.pop(key, None)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a JSON array.")
    return [_object(item, key) for item in value]


def _index(value: object) -> PowerPriceIndex:
    options = _object(value, "index")
    levels = _object(options.pop("levels", None), "index levels")
    return PowerPriceIndex(
        levels={_date(key): level for key, level in levels.items()}, **options
    )


def _contract(row: dict[str, Any]) -> PowerContract:
    row["start_utc"] = _timestamp(row.get("start_utc"))
    row["end_utc"] = _timestamp(row.get("end_utc"))
    if row.get("index") is not None:
        row["index"] = _index(row["index"])
    return PowerContract(**row)


def _datetimes(row: dict[str, Any]) -> None:
    row["start_utc"] = _timestamp(row.get("start_utc"))
    row["payment_date"] = _date(row.get("payment_date"))


def _metered(row: dict[str, Any]) -> MeteredInterval:
    _datetimes(row)
    row["end_utc"] = _timestamp(row.get("end_utc"))
    return MeteredInterval(**row)


def _terms(row: dict[str, Any]) -> PowerContractInterval:
    _datetimes(row)
    return PowerContractInterval(**row)


def settle_power_json(text: str | bytes) -> PowerSettlement:
    """Decode a strict schema-version-1 request and use the common settlement API."""
    request = _object(load_json_without_duplicates(text), "Settlement request")
    version = request.pop("schema_version", None)
    if type(version) is not int or version != 1:
        raise ValueError("Power settlement schema_version must be 1.")
    observations = [_metered(row) for row in _records(request, "observations")]
    contracts = [_contract(row) for row in _records(request, "contracts")]
    terms = [_terms(row) for row in _records(request, "contract_intervals")]
    for key in ("first_day", "end_day"):
        request[key] = _date(request.get(key))
    if request.get("eligible_energy") is not None:
        eligible = _object(request["eligible_energy"], "eligible_energy")
        normalised = {_timestamp(key): amount for key, amount in eligible.items()}
        if len(normalised) != len(eligible):
            raise ValueError("Duplicate UTC interval in eligible_energy.")
        request["eligible_energy"] = normalised
    return settle_power_contracts(observations, contracts, terms, **request)

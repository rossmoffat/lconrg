"""Decode dates and records in versioned settlement requests."""

from datetime import date
from typing import Any


def _date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError("Use YYYY-MM-DD for local dates.")
    parsed = date.fromisoformat(value)
    if value != parsed.isoformat():
        raise ValueError("Use YYYY-MM-DD for local dates.")
    return parsed


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return dict(value)


def _records(request: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = request.pop(key, None)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a JSON array.")
    return [_object(item, key) for item in value]

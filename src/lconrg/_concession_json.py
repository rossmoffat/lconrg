"""Decode the versioned concession settlement request for the CLI."""

from ._settlement_json import _date, _object, _records
from .case import load_json_without_duplicates
from .concessions import (
    ConcessionPeriod,
    ConcessionSettlement,
    ConcessionTerms,
    settle_concession,
)


def settle_concession_json(text: str | bytes) -> ConcessionSettlement:
    """Decode a strict schema-version-1 request and call the settlement API."""
    request = _object(load_json_without_duplicates(text), "Concession request")
    version = request.pop("schema_version", None)
    if type(version) is not int or version != 1:
        raise ValueError("Concession schema_version must be 1.")
    terms = ConcessionTerms(**_object(request.pop("terms", None), "terms"))
    records = _records(request, "periods")
    if request:
        raise ValueError("Unexpected fields in concession request.")
    periods = []
    for row in records:
        for key in ("start_date", "end_date", "payment_date"):
            row[key] = _date(row.get(key))
        periods.append(ConcessionPeriod(**row))
    return settle_concession(terms, periods)

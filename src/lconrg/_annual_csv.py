"""Shared structure and monetary-basis resolution for wide annual CSVs."""

import math
import re
from collections import Counter
from collections.abc import Iterator

from .dated import month
from .scenario import _MarketYearPrecedence

_REQUIRED_METADATA = {"year", "price_basis"}
_PRICE_BASE_COLUMNS = {"price_base_year", "price_base_date"}
_SourceBasis = tuple[str, int | None, str | None]


def _data_columns(header: list[str]) -> list[str]:
    if header:
        header[0] = header[0].removeprefix("\ufeff")
    duplicates = sorted(field for field, count in Counter(header).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate CSV column(s): {', '.join(duplicates)}.")
    columns = set(header)
    missing = sorted(_REQUIRED_METADATA - columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}.")
    if not columns & _PRICE_BASE_COLUMNS:
        raise ValueError("Missing required column: price_base_year or price_base_date.")
    return [
        field
        for field in header
        if field not in _REQUIRED_METADATA and field not in _PRICE_BASE_COLUMNS
    ]


def _annual_rows(
    rows: Iterator[list[str]], header: list[str]
) -> Iterator[tuple[int, dict[str, str], _SourceBasis]]:
    seen: set[int] = set()
    previous = None
    for cells in rows:
        if len(cells) != len(header):
            raise ValueError(f"Expected {len(header)} columns, got {len(cells)}.")
        row = dict(zip(header, cells, strict=True))
        year = _integer(row["year"], "year")
        if year in seen:
            raise ValueError(f"Duplicate year {year}.")
        seen.add(year)
        convention = _basis(row, year)
        if previous is not None and previous != convention:
            raise ValueError(
                f"Year {year} has inconsistent price_basis or price_base_year/date."
            )
        previous = convention
        yield year, row, convention


def _integer(cell: str, field: str) -> int:
    if not re.fullmatch(r"[+-]?[0-9]+", cell.strip()):
        raise ValueError(f"{field} must contain an integer year, got {cell!r}.")
    return int(cell)


def _basis(row: dict[str, str], year: int) -> tuple[str, int | None, str | None]:
    basis = row["price_basis"].strip()
    base_year = row.get("price_base_year", "").strip()
    base_date = row.get("price_base_date", "").strip()
    if basis == "real":
        if base_date:
            try:
                date_year = month(base_date) // 12
            except ValueError as exc:
                raise ValueError(f"price_base_date for year {year}: {exc}") from exc
            return basis, date_year, base_date
        if not base_year:
            raise ValueError(
                f"For year {year}, real prices require price_base_year or "
                "price_base_date."
            )
        return basis, _integer(base_year, f"price_base_year for year {year}"), None
    if basis != "nominal":
        raise ValueError(f"For year {year}, price_basis must be real or nominal.")
    if base_year or base_date:
        raise ValueError(
            f"For year {year}, price_base_year and price_base_date must be empty "
            "for nominal prices."
        )
    return basis, None, None


def _price(cell: str, field: str, year: int) -> float:
    try:
        value = float(cell)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ValueError(f"{field} for year {year} must be finite, got {cell!r}.")
    return value


def _legacy_year_precedence(
    supplied: set[str], effective_year: int | None
) -> _MarketYearPrecedence:
    ignored: set[int] = set()
    invalid = False
    for cell in supplied:
        # The legacy cell has no effect on validation once a valid month
        # is supplied. Do not publish arbitrary ignored text.
        match = re.fullmatch(r"([+-]?)0*([0-9]{1,4})", cell)
        if match is None:
            invalid = True
            continue
        year = int("".join(match.groups()))
        if year != effective_year:
            ignored.add(year)
    return _MarketYearPrecedence(tuple(sorted(ignored)), invalid)

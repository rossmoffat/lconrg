"""Load annual market forecasts and apply their monetary basis to a case."""

import csv
import io
import math
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from itertools import islice
from numbers import Integral
from os import PathLike
from pathlib import Path
from typing import BinaryIO, TextIO

from ._pricing import _price_basis_overrides
from .dated import month
from .scenario import (
    MONETARY_INPUTS,
    PRICE_FIELDS,
    FinancialAssumptions,
    PlantSpec,
    Scenario,
    _ImportedMarketPrice,
    _MarketYearPrecedence,
)

MarketSource = str | PathLike[str] | TextIO | BinaryIO
_REQUIRED_METADATA = {"year", "price_basis"}
_PRICE_BASE_COLUMNS = {"price_base_year", "price_base_date"}


@dataclass(frozen=True)
class MarketProfile:
    """Annual market prices selected for a plant's operating years.

    Attributes
    ----------
    prices : dict
        Map each supplied market field to its calendar-year prices. Fuel is
        in GBP/MWh of fuel; carbon and storage are in GBP/tonne of CO₂.
    price_basis : str
        The common monetary basis, either ``real`` or ``nominal``.
    price_base_year : int or None
        Purchasing-power year for real prices, taken from the date when given.
        Nominal prices are in their forecast year's pounds and have no common
        price base year.
    source_name : str
        Path or stream name used in diagnostics.
    price_base_date : str or None
        Explicit purchasing-power month for real prices in dated cases.
    """

    prices: dict[str, dict[int, float]]
    price_basis: str
    price_base_year: int | None
    source_name: str
    price_base_date: str | None = None
    _year_precedence: _MarketYearPrecedence = dataclass_field(
        default_factory=_MarketYearPrecedence, repr=False, compare=False
    )

    def apply(
        self, scenario: Scenario, financial: FinancialAssumptions
    ) -> tuple[Scenario, FinancialAssumptions]:
        """Apply these prices and their basis to copies of the case inputs.

        Parameters
        ----------
        scenario : Scenario
            Columns present in this profile replace their scenario prices.
            All other inputs retain their values.
        financial : FinancialAssumptions
            Existing inflation and discount assumptions. Inflation is opt-in.
            With inflation enabled, specify the case price base year if other
            inputs also use real prices. This avoids assigning those inputs
            an implicit purchasing-power year.

        Returns
        -------
        tuple of Scenario and FinancialAssumptions
            Pass both objects to ``calculate_lcoe`` with the plant used to select
            the forecast window. Per-field basis overrides carry the file's
            convention into the calculation.

        Raises
        ------
        ValueError
            An explicit basis override or real price base year conflicts with
            the forecast, or a common real price base year is ambiguous.
        """
        overrides = _price_basis_overrides(financial)
        imported = replace(
            scenario,
            **{
                name: _ImportedMarketPrice(
                    values,
                    price_base_date=self.price_base_date,
                    year_precedence=self._year_precedence,
                )
                for name, values in self.prices.items()
            },
        )
        if self.price_base_date is not None and financial.dated is None:
            raise ValueError(
                f"{self.source_name}: a price_base_date requires financial.dated."
            )
        if (
            financial.reporting_price_base_year is not None
            or financial.dated is not None
        ):
            return imported, self._source_finance(financial, overrides)

        for field in self.prices:
            if field in overrides and overrides[field] != self.price_basis:
                raise ValueError(
                    f"{self.source_name}: {field} has price_basis {self.price_basis}, "
                    f"conflicting with the case override {overrides[field]}."
                )
            overrides[field] = self.price_basis

        price_year = financial.price_base_year
        if self.price_base_year is not None:
            if price_year is not None and price_year != self.price_base_year:
                raise ValueError(
                    f"{self.source_name}: price_base_year {self.price_base_year} "
                    f"conflicts with case price_base_year {price_year}."
                )
            other_inputs = set(MONETARY_INPUTS.values()) - self.prices.keys()
            if (
                price_year is None
                and financial.inflation_rate is not None
                and any(
                    overrides.get(field, financial.price_basis) == "real"
                    for field in other_inputs
                )
            ):
                raise ValueError(
                    f"{self.source_name}: set financial.price_base_year to confirm "
                    f"other real inputs use the forecast year {self.price_base_year}."
                )
            price_year = self.price_base_year

        return imported, replace(
            financial, price_base_year=price_year, price_basis_overrides=overrides
        )

    def _source_finance(
        self, financial: FinancialAssumptions, overrides: dict[str, str]
    ) -> FinancialAssumptions:
        years = dict(financial.price_base_year_overrides)
        dates = dict(financial.price_base_date_overrides)
        for name in self.prices:
            overrides[name] = self.price_basis
            dates.pop(name, None)
            if self.price_base_date is not None:
                dates[name] = self.price_base_date
            if self.price_base_year is None:
                years.pop(name, None)
            else:
                years[name] = self.price_base_year
        return replace(
            financial,
            price_basis_overrides=overrides,
            price_base_year_overrides=years,
            price_base_date_overrides=dates,
        )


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


def _fields(header: list[str]) -> list[str]:
    duplicates = sorted(field for field, count in Counter(header).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate CSV column(s): {', '.join(duplicates)}.")
    columns = set(header)
    missing = sorted(_REQUIRED_METADATA - columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}.")
    if not columns & _PRICE_BASE_COLUMNS:
        raise ValueError("Missing required column: price_base_year or price_base_date.")
    unknown = sorted(
        columns - _REQUIRED_METADATA - _PRICE_BASE_COLUMNS - set(PRICE_FIELDS)
    )
    if unknown:
        raise ValueError(f"Unknown column(s): {', '.join(unknown)}.")
    fields = [field for field in PRICE_FIELDS if field in header]
    if not fields:
        raise ValueError("Supply at least one market price column.")
    return fields


def _check_coverage(
    selected_years: dict[int, float], years: range, fields: list[str]
) -> None:
    missing = list(islice((year for year in years if year not in selected_years), 1001))
    if missing:
        detail = ""
        if len(missing) > 1:
            shown = ", ".join(map(str, missing[:1000]))
            suffix = ", …" if len(missing) > 1000 else ""
            detail = f" Missing years: {shown}{suffix}."
        raise ValueError(
            f"Missing operating year {missing[0]} for {', '.join(fields)}.{detail}"
        )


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


def _read_rows(
    rows: Iterator[list[str]],
    header: list[str],
    fields: list[str],
    years: range,
    source_name: str,
) -> MarketProfile:
    seen: set[int] = set()
    legacy_years: set[str] = set()
    basis = None
    prices: dict[str, dict[int, float]] = {field: {} for field in fields}
    for cells in rows:
        if len(cells) != len(header):
            raise ValueError(f"Expected {len(header)} columns, got {len(cells)}.")
        row = dict(zip(header, cells, strict=True))
        year = _integer(row["year"], "year")
        if year in seen:
            raise ValueError(f"Duplicate year {year}.")
        seen.add(year)
        convention = _basis(row, year)
        if basis is not None and basis != convention:
            raise ValueError(
                f"Year {year} has inconsistent price_basis or price_base_year/date."
            )
        basis = convention
        if year in years:
            if convention[2] is not None and (
                legacy := row.get("price_base_year", "").strip()
            ):
                legacy_years.add(legacy)
            for field in fields:
                prices[field][year] = _price(row[field], field, year)

    if basis is None:
        raise ValueError("The forecast has no data rows.")
    _check_coverage(prices[fields[0]], years, fields)
    return MarketProfile(
        prices,
        basis[0],
        basis[1],
        source_name,
        basis[2],
        _legacy_year_precedence(legacy_years, basis[1]),
    )


def _parse(stream: TextIO, years: range, source_name: str) -> MarketProfile:
    rows = csv.reader(stream, strict=True)
    try:
        header = next(rows, [])
        if header:
            header[0] = header[0].removeprefix("\ufeff")
        fields = _fields(header)
        return _read_rows(rows, header, fields, years, source_name)
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{source_name} (line {rows.line_num}): {exc}") from exc


def load_market_profile(
    source: MarketSource, *, start_year: int, lifetime_years: int
) -> MarketProfile:
    r"""Read a market CSV and select the inclusive operating-year window.

    Parameters
    ----------
    source : path or readable text or binary stream
        A comma-separated UTF-8 file (optional BOM). Supply ``year``,
        ``price_basis``, at least one of ``price_base_year`` and
        ``price_base_date``, and one or more of
        ``fuel_price_gbp_per_mwh``, ``carbon_price_gbp_per_tonne``, and
        ``co2_transport_storage_gbp_per_tonne``. Paths are opened and closed by
        this function. Streams are read from their current position and left
        open; rewind before reusing one.

        For real prices, a nonempty ``price_base_date`` (YYYY-MM) takes
        precedence over ``price_base_year`` and requires a dated calculation.
        A year-only real basis uses December in dated calculations. For
        nominal prices, leave any price base columns empty.
    start_year : int
        First calendar year of generation.
    lifetime_years : int
        Positive number of consecutive operating years to select.

    Returns
    -------
    MarketProfile
        Finite prices for each selected year and the file's common monetary
        basis. Zero and negative prices are accepted. Out-of-window prices
        are ignored; year uniqueness and basis consistency apply to every row.

    Raises
    ------
    ValueError
        The operating window, file encoding, CSV structure, price basis,
        selected prices, or coverage is invalid.
    OSError
        The path cannot be opened or the input cannot be read.

    Examples
    --------
    Calculate the cost of generation with fuel at £20/MWh of fuel, a 50%
    efficient plant and no other costs.

    >>> from io import StringIO
    >>> from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe
    >>> data = "year,price_basis,price_base_year,fuel_price_gbp_per_mwh"
    >>> source = StringIO(data + "\n2030,real,2025,20")
    >>> market = load_market_profile(source, start_year=2030, lifetime_years=1)
    >>> case, finance = market.apply(Scenario(1), FinancialAssumptions(2030, 0))
    >>> plant = PlantSpec(capacity_mw=1, efficiency=0.5, start_year=2030,
    ...                   lifetime_years=1)
    >>> calculate_lcoe(plant, case, finance).lcoe_gbp_per_mwh
    40.0
    """
    if not isinstance(start_year, Integral) or isinstance(start_year, bool):
        raise ValueError("start_year must be an integer year.")
    if (
        not isinstance(lifetime_years, Integral)
        or isinstance(lifetime_years, bool)
        or lifetime_years < 1
    ):
        raise ValueError("lifetime_years must be a positive integer.")
    years = range(int(start_year), int(start_year) + int(lifetime_years))
    if isinstance(source, (str, PathLike)):
        with Path(source).open(encoding="utf-8-sig", newline="") as stream:
            return _parse(stream, years, str(source))
    name = str(getattr(source, "name", "<market CSV>"))
    contents = source.read()
    if isinstance(contents, bytes):
        try:
            contents = contents.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{name}: expected UTF-8 CSV data: {exc}") from exc
    return _parse(io.StringIO(contents, newline=""), years, name)


def _market_from_bytes(data: bytes, path: Path, plant: PlantSpec) -> MarketProfile:
    stream = io.BytesIO(data)
    stream.name = str(path)
    return load_market_profile(
        stream, start_year=plant.start_year, lifetime_years=plant.lifetime_years
    )

"""Resolve named annual project receipts on the declared DCF basis."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum, isclose
from typing import cast

import pandas as pd

from .dcf import DCFProject
from .fx import _finite


@dataclass(frozen=True)
class _ReceiptStream:
    kind: str
    source: str
    cash: dict[int, float]
    billed_kw: dict[int, float]
    missing_price_years: frozenset[int]


def _object(value: object, label: str, allowed: set[str] | None = None) -> Mapping:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object with string keys.")
    if allowed is not None and (extra := value.keys() - allowed):
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(extra))}.")
    return value


def _year(key: object, label: str) -> int:
    if isinstance(key, str) and key.isascii() and key.isdecimal():
        key = int(key)
    if type(key) is not int or not 1 <= key <= 9999:
        raise ValueError(f"{label} requires integer calendar years from 1 to 9999.")
    return key


def _schedule(value: object, label: str) -> dict[int, float]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{label} requires a nonempty annual schedule.")
    result: dict[int, float] = {}
    for key, amount in value.items():
        year = _year(key, label)
        if year in result:
            raise ValueError(f"{label} has duplicate year {year}.")
        result[year] = _finite(amount, f"{label} in {year}")
    return result


def _annual_prices(
    value: object, years: set[int], *, partial: bool
) -> dict[int, float]:
    if not isinstance(value, Mapping):
        return dict.fromkeys(years, _finite(cast(float, value), "Receipt price"))
    prices = _schedule(value, "Receipt price")
    if prices.keys() - years or (not partial and years - prices.keys()):
        raise ValueError("Receipt prices must match the supported payment years.")
    return prices


def _cash_product(volume: float, price: float, year: int) -> float:
    cash = _finite(volume * price, f"Receipt in {year}")
    if cash == 0 and volume != 0 and price != 0:
        raise ValueError(f"Receipt in {year} is outside the supported numeric range.")
    return cash


def _capacity(stream: Mapping, source: str) -> _ReceiptStream:
    _object(
        stream, "capacity stream", {"kind", "source", "billed_kw", "price_per_kw_year"}
    )
    volume = _schedule(stream.get("billed_kw"), "Billed capacity kW")
    if min(volume.values()) < 0:
        raise ValueError("Billed capacity kW must be nonnegative.")
    prices = (
        _annual_prices(stream["price_per_kw_year"], set(volume), partial=True)
        if "price_per_kw_year" in stream
        else {}
    )
    missing = frozenset(
        year for year, kw in volume.items() if kw > 0 and year not in prices
    )
    cash = {
        year: _cash_product(kw, prices.get(year, 0.0), year)
        for year, kw in volume.items()
        if year not in missing
    }
    return _ReceiptStream("capacity", source, cash, volume, missing)


def _stream(raw: object, generation: pd.Series | None) -> _ReceiptStream:
    stream = _object(raw, "receipt stream")
    kind, source = stream.get("kind"), stream.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("A receipt stream requires a nonblank source.")
    if kind == "capacity":
        return _capacity(stream, source)
    if kind == "energy" and "achieved_price_per_mwh" in stream:
        _object(stream, "energy stream", {"kind", "source", "achieved_price_per_mwh"})
        if generation is None:
            raise ValueError(
                "Achieved energy prices require shared annual plant costs."
            )
        prices = _annual_prices(
            stream["achieved_price_per_mwh"], set(generation.index), partial=False
        )
        cash = {
            year: _cash_product(generation[year], price, year)
            for year, price in prices.items()
        }
    elif kind in ("energy", "ancillary", "other"):
        _object(stream, f"{kind} stream", {"kind", "source", "cash"})
        cash = _schedule(stream.get("cash"), "Receipt cash")
    else:
        raise ValueError("Receipt kind must be energy, capacity, ancillary or other.")
    return _ReceiptStream(kind, source, cash, {}, frozenset())


def _streams(
    raw: object,
    project: DCFProject,
    price_base_year: int | None,
    generation: pd.Series | None,
) -> dict[str, _ReceiptStream]:
    block = _object(
        raw,
        "annual_receipts",
        {"schema_version", "currency", "cash_flow_basis", "price_base_year", "streams"},
    )
    if type(block.get("schema_version")) is not int or block["schema_version"] != 1:
        raise ValueError("annual_receipts.schema_version must be 1.")
    if (
        not project.cash_flow_basis
        or block.get("cash_flow_basis") != project.cash_flow_basis
    ):
        raise ValueError("annual_receipts must match the declared DCF cash-flow basis.")
    if block.get("currency") != project.currency:
        raise ValueError("annual_receipts.currency must match dcf.currency.")
    _validate_price_year(block, project, price_base_year)
    configured = _object(block.get("streams"), "annual_receipts.streams")
    if not configured:
        raise ValueError("annual_receipts requires at least one named stream.")
    streams = {}
    for key, raw_stream in configured.items():
        if (
            not key
            or not key.isprintable()
            or key != key.strip()
            or key.startswith(("=", "+", "-", "@"))
        ):
            raise ValueError(f"Invalid receipt stream identifier: {key!r}.")
        try:
            streams[key] = _stream(raw_stream, generation)
        except ValueError as exc:
            raise ValueError(f"Stream {key!r}: {exc}") from exc
    if sum(stream.kind == "energy" for stream in streams.values()) > 1:
        raise ValueError("Supply one energy stream to allocate net generation once.")
    return streams


def _validate_price_year(
    block: Mapping, project: DCFProject, price_base_year: int | None
) -> None:
    if project.cash_flow_basis == "nominal":
        if "price_base_year" in block:
            raise ValueError("Nominal annual_receipts must omit price_base_year.")
        return
    year = block.get("price_base_year")
    if type(year) is not int or not 1 <= year <= 9999:
        raise ValueError("Real annual_receipts requires an integer price_base_year.")
    if price_base_year is not None and price_base_year != year:
        raise ValueError("annual_receipts.price_base_year must match shared DCF costs.")


def _total_receipts(
    streams: Mapping[str, _ReceiptStream],
    target: str | None = None,
    window: frozenset[int] = frozenset(),
) -> dict[int, float]:
    cash: dict[int, list[float]] = {}
    for key, stream in streams.items():
        if stream.missing_price_years - (window if key == target else frozenset()):
            raise ValueError(
                f"Forecast prices are missing for retained stream {key!r}."
            )
        for year, amount in stream.cash.items():
            if key != target or year not in window:
                cash.setdefault(year, []).append(amount)
    try:
        return {year: fsum(amounts) for year, amounts in cash.items()}
    except OverflowError as exc:
        raise ValueError("Named receipts exceed the supported numeric range.") from exc


def _constant_forecast(
    stream: _ReceiptStream, capacity: Mapping[int, float]
) -> float | None:
    paid = [year for year, kw in capacity.items() if kw > 0]
    if not paid or not stream.cash.keys() >= set(paid):
        return None
    rate = stream.cash[paid[0]] / capacity[paid[0]]
    return (
        rate
        if all(
            isclose(stream.cash[year], rate * capacity[year], rel_tol=1e-14, abs_tol=0)
            for year in paid
        )
        else None
    )

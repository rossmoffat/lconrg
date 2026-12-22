"""Import and replay externally supplied joint market observations."""

import csv
import re
from base64 import b64decode, b64encode
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from importlib import import_module
from io import BytesIO, StringIO
from math import isfinite
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from ._split_case import _document, _identifier, _section
from .case import load_json_without_duplicates
from .dated import exact_date, month
from .fx import FxQuote, FxRates
from .replay import _checksum, _json

_FIELDS = (
    "path_id",
    "date",
    "series_id",
    "unit",
    "price_basis",
    "price_base_month",
    "value",
)
_MONEY_UNITS = {"power": "MWh", "fuel": "MWh_fuel", "carbon": "tCO2e"}
_UNITS = {
    "demand": {"MWh"},
    "weather": {"degC", "m/s", "W/m2", "mm"},
    "rate": {"fraction"},
    "inflation": {"fraction"},
}
_CURRENCY = {"GBP", "EUR", "USD"}
_MANIFEST = {
    "source_id",
    "vintage",
    "as_of",
    "observations_file",
    "calendar",
    "series",
    "paths",
}
_WEIGHT = re.compile(r"(?:0|1)(?:\.[0-9]{1,18})?")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True, slots=True)
class MarketPathCalendar:
    """Inclusive daily, month-start or year-start calendar shared by all paths."""

    frequency: str
    start: date
    end: date

    def _index(self, on: date) -> int:
        if self.frequency == "daily":
            return on.toordinal()
        if self.frequency == "monthly" and on.day == 1:
            return on.year * 12 + on.month
        if self.frequency == "annual" and (on.month, on.day) == (1, 1):
            return on.year
        raise ValueError(f"{on} does not lie on the {self.frequency} calendar.")


@dataclass(frozen=True, slots=True)
class MarketPathSeries:
    """Interpret a series by kind, explicit unit and optional price convention."""

    kind: str
    unit: str
    price_basis: str | None
    price_base_month: str | None


@dataclass(frozen=True, slots=True)
class MarketObservation:
    """One dated joint observation, with values indexed by series ID."""

    on: date
    values: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class MarketPath:
    """An ordered joint path with an exact decimal weight or an unweighted stress."""

    path_id: str
    weight: Decimal | None
    observations: tuple[MarketObservation, ...]


@dataclass(frozen=True, slots=True)
class MarketPathSet:
    """Validated paths, conventions and original source fingerprints."""

    source_id: str
    vintage: str
    as_of: date
    calendar: MarketPathCalendar
    series: Mapping[str, MarketPathSeries]
    weighted_paths: tuple[MarketPath, ...]
    stresses: tuple[MarketPath, ...]
    source_hashes: Mapping[str, str]


def _calendar(raw: object) -> MarketPathCalendar:
    config = _section(raw, "calendar", {"frequency", "start", "end"}, set())
    frequency = config["frequency"]
    if frequency not in ("daily", "monthly", "annual"):
        raise ValueError("Calendar frequency must be daily, monthly or annual.")
    start = exact_date(config["start"], "calendar.start")
    end = exact_date(config["end"], "calendar.end")
    calendar = MarketPathCalendar(frequency, start, end)
    if calendar._index(end) < calendar._index(start):
        raise ValueError("Calendar end precedes its start.")
    return calendar


def _fx_pair(unit: str) -> tuple[str, str]:
    target, _, source = unit.partition("/")
    if target not in _CURRENCY or source not in _CURRENCY or target == source:
        raise ValueError("FX unit must declare distinct target/source currency codes.")
    return source, target


def _series_unit(kind: str, unit: str, series_id: str) -> None:
    currency, _, denominator = unit.partition("/")
    if kind in _MONEY_UNITS:
        if currency not in _CURRENCY or denominator != _MONEY_UNITS[kind]:
            raise ValueError(f"{series_id}: invalid {kind} unit {unit!r}.")
    elif kind == "fx":
        _fx_pair(unit)
    elif unit not in _UNITS.get(kind, set()):
        raise ValueError(f"{series_id}: unsupported kind or unit {kind!r}/{unit!r}.")


def _series_terms(raw: object, series_id: str) -> MarketPathSeries:
    info = _section(
        raw, series_id, {"kind", "unit"}, {"price_basis", "price_base_month"}
    )
    kind = _identifier(info["kind"], f"{series_id} kind")
    unit = _identifier(info["unit"], f"{series_id} unit")
    _series_unit(kind, unit, series_id)
    basis = info.get("price_basis")
    if kind in _MONEY_UNITS or kind == "rate":
        if basis not in ("real", "nominal"):
            raise ValueError(f"{series_id}: price_basis must be real or nominal.")
    elif "price_basis" in info:
        raise ValueError(f"{series_id}: price_basis does not apply to {kind}.")
    base_month = info.get("price_base_month")
    if kind in _MONEY_UNITS and basis == "real":
        month(base_month)
    elif "price_base_month" in info:
        raise ValueError(f"{series_id}: price_base_month applies only to real prices.")
    return MarketPathSeries(kind, unit, basis, base_month)


def _series(raw: object) -> dict[str, MarketPathSeries]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("series must declare at least one series.")
    definitions = {
        _identifier(key, "series ID"): _series_terms(value, key)
        for key, value in raw.items()
    }
    fx_pairs = [item.unit for item in definitions.values() if item.kind == "fx"]
    if len(set(fx_pairs)) != len(fx_pairs):
        raise ValueError("Duplicate FX quote direction across series.")
    return definitions


def _weight(raw: object, path_id: str) -> Decimal:
    if not isinstance(raw, str) or not _WEIGHT.fullmatch(raw):
        raise ValueError(f"{path_id}: weight must be a decimal string in [0, 1].")
    weight = Decimal(raw)
    if weight > 1:
        raise ValueError(f"{path_id}: weight exceeds one.")
    return weight


def _path_ids(raw: object, stresses: object) -> dict[str, Decimal | None]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("paths must contain at least one weighted path.")
    if not isinstance(stresses, list):
        raise ValueError("stresses must list unweighted path IDs.")
    paths: dict[str, Decimal | None] = {}
    total = Fraction()
    for item in raw:
        entry = _section(item, "weighted path", {"id", "weight"}, set())
        path_id = _identifier(entry["id"], "path ID")
        if path_id in paths:
            raise ValueError(f"Duplicate path ID {path_id!r}.")
        weight = _weight(entry["weight"], path_id)
        paths[path_id] = weight
        total += Fraction(weight)
    if total != 1:
        raise ValueError("Weighted path weights must sum to exactly one.")
    for item in stresses:
        path_id = _identifier(item, "stress ID")
        if path_id in paths:
            raise ValueError(f"Duplicate path ID {path_id!r}.")
        paths[path_id] = None
    return paths


def _manifest_name(raw: object) -> str:
    if (
        not isinstance(raw, str)
        or raw in ("", ".", "..")
        or not raw.isprintable()
        or any(separator in raw for separator in ("/", "\\", ":"))
    ):
        raise ValueError("Invalid market-path manifest filename.")
    return raw


def _source_name(value: object) -> str:
    name = _identifier(value, "observations_file")
    path = PurePosixPath(name)
    if (
        path.as_posix() != name
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or ":" in name
    ):
        raise ValueError(
            "Observations file must be a canonical manifest-relative path."
        )
    if path.suffix not in (".csv", ".parquet"):
        raise ValueError("Observations file must end in .csv or .parquet.")
    return name


def _check_columns(names: Sequence[str]) -> None:
    if len(names) != len(_FIELDS) or set(names) != set(_FIELDS):
        raise ValueError(
            f"Observations must have exactly these columns: {', '.join(_FIELDS)}."
        )


def _csv_rows(data: bytes) -> Iterator[dict[str, object]]:
    reader = csv.reader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    try:
        names = next(reader, [])
        _check_columns(names)
        for row in reader:
            if len(row) != len(names):
                raise ValueError(f"Invalid CSV row width at line {reader.line_num}.")
            yield dict(zip(names, row, strict=True))
    except csv.Error as exc:
        raise ValueError(
            f"Invalid observations CSV at line {reader.line_num}."
        ) from exc


def _parquet_rows(data: bytes) -> Iterator[dict[str, object]]:
    try:
        parquet = import_module("pyarrow.parquet")
    except ImportError as exc:
        raise ValueError(
            "Parquet inputs require the lconrg-uk[parquet] extra."
        ) from exc
    try:
        source = parquet.ParquetFile(BytesIO(data))
        _check_columns(source.schema_arrow.names)
        for batch in source.iter_batches():
            yield from batch.to_pylist()
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid observations Parquet: {exc}") from exc


def _value(raw: object, series: MarketPathSeries, label: str) -> float:
    if isinstance(raw, str) and not _NUMBER.fullmatch(raw):
        raise ValueError(f"{label}: expected a finite numeric value.")
    if type(raw) not in (str, int, float, Decimal):
        raise ValueError(f"{label}: expected a finite numeric value.")
    try:
        exact = Decimal(str(raw))
        value = float(exact)
    except (InvalidOperation, OverflowError, ValueError) as exc:
        raise ValueError(f"{label}: expected a finite numeric value.") from exc
    if not isfinite(value) or (value == 0 and exact != 0):
        raise ValueError(f"{label}: expected a representable finite value.")
    if series.kind in ("rate", "inflation") and value <= -1:
        raise ValueError(f"{label}: annual fraction must be greater than -1.")
    if series.kind in ("demand", "weather") and series.unit != "degC" and value < 0:
        raise ValueError(f"{label}: {series.unit} must be nonnegative.")
    return value


def _convention(raw: object, expected: str | None, field: str) -> None:
    actual = None if raw == "" else raw
    if actual != expected:
        raise ValueError(f"Inconsistent {field}.")


def _read_observations(
    rows: Iterator[dict[str, object]],
    paths: Mapping[str, Decimal | None],
    calendar: MarketPathCalendar,
    series: Mapping[str, MarketPathSeries],
) -> dict[str, dict[date, dict[str, float]]]:
    joint: dict[str, dict[date, dict[str, float]]] = {path_id: {} for path_id in paths}
    for row in rows:
        path_id = _identifier(row["path_id"], "path ID")
        if path_id not in joint:
            raise ValueError(f"Undeclared path ID {path_id!r}.")
        raw_date = row["date"]
        on = (
            raw_date
            if type(raw_date) is date
            else exact_date(raw_date, "observation date")
        )
        if not calendar.start <= on <= calendar.end:
            raise ValueError(f"{path_id}: date {on} is outside the calendar.")
        calendar._index(on)
        series_id = _identifier(row["series_id"], "series ID")
        if series_id not in series:
            raise ValueError(f"Undeclared series ID {series_id!r}.")
        terms = series[series_id]
        label = f"{path_id}, {on}, {series_id}"
        if row["unit"] != terms.unit:
            raise ValueError(f"{label}: incompatible unit or FX quote direction.")
        _convention(row["price_basis"], terms.price_basis, f"price basis for {label}")
        _convention(
            row["price_base_month"],
            terms.price_base_month,
            f"price base month for {label}",
        )
        observed = joint[path_id].setdefault(on, {})
        if series_id in observed:
            raise ValueError(f"Duplicate observation for {label}.")
        observed[series_id] = _value(row["value"], terms, label)
    return joint


def _make_path(
    path_id: str,
    weight: Decimal | None,
    rows: dict[date, dict[str, float]],
    calendar: MarketPathCalendar,
    series: Mapping[str, MarketPathSeries],
) -> MarketPath:
    expected = calendar._index(calendar.end) - calendar._index(calendar.start) + 1
    if len(rows) != expected:
        raise ValueError(
            f"{path_id}: calendar has gaps ({len(rows)} of {expected} dates)."
        )
    fx_pairs = {
        key: _fx_pair(info.unit) for key, info in series.items() if info.kind == "fx"
    }
    observations = []
    for on, actual in sorted(rows.items()):
        if missing := series.keys() - actual.keys():
            raise ValueError(
                f"{path_id}, {on}: missing series {', '.join(sorted(missing))}."
            )
        if fx_pairs:
            try:
                FxRates(
                    FxQuote(on, *pair, actual[key]) for key, pair in fx_pairs.items()
                )
            except ValueError as exc:
                raise ValueError(f"{path_id}, {on}: {exc}") from exc
        values = MappingProxyType({key: actual[key] for key in series})
        observations.append(MarketObservation(on, values))
    return MarketPath(path_id, weight, tuple(observations))


def _load(name: str, read: Callable[[str], bytes]) -> MarketPathSet:
    _manifest_name(name)
    manifest_data = read(name)
    data = _document(
        load_json_without_duplicates(manifest_data),
        Path(name),
        "lconrg.market-paths",
        _MANIFEST,
        {"stresses"},
    )
    source_id = _identifier(data["source_id"], "source ID")
    vintage = _identifier(data["vintage"], "source vintage")
    as_of = exact_date(data["as_of"], "as_of")
    calendar = _calendar(data["calendar"])
    series = _series(data["series"])
    paths = _path_ids(data["paths"], data.get("stresses", []))
    observations_name = _source_name(data["observations_file"])
    if name == observations_name:
        raise ValueError("Manifest and observations must be separate files.")
    observations_data = read(observations_name)
    decode = _csv_rows if observations_name.endswith(".csv") else _parquet_rows
    joint = _read_observations(decode(observations_data), paths, calendar, series)
    resolved = [
        _make_path(path_id, weight, joint[path_id], calendar, series)
        for path_id, weight in paths.items()
    ]
    return MarketPathSet(
        source_id,
        vintage,
        as_of,
        calendar,
        MappingProxyType(series),
        tuple(path for path in resolved if path.weight is not None),
        tuple(path for path in resolved if path.weight is None),
        MappingProxyType(
            {
                name: _checksum(manifest_data),
                observations_name: _checksum(observations_data),
            }
        ),
    )


def load_market_paths(path: str | Path) -> MarketPathSet:
    """Load joint observations from a versioned market-path manifest and table."""
    source = Path(path)
    return _load(source.name, lambda name: (source.parent / name).read_bytes())


def capture_market_paths(path: str | Path) -> dict:
    """Validate and capture exact manifest and table bytes for offline replay."""
    source = Path(path)
    files: dict[str, bytes] = {}

    def read(name: str) -> bytes:
        files[name] = (source.parent / name).read_bytes()
        return files[name]

    result = _load(source.name, read)
    payload = {
        "format": "lconrg.market-path-snapshot",
        "schema_version": 1,
        "manifest": source.name,
        "sources": {
            name: {
                "base64": b64encode(data).decode("ascii"),
                "sha256": result.source_hashes[name],
            }
            for name, data in files.items()
        },
    }
    return {**payload, "sha256": _checksum(_json(payload).encode("ascii"))}


def _snapshot_bytes(raw: object, name: str) -> bytes:
    source = _section(raw, name, {"base64", "sha256"}, set())
    try:
        encoded = source["base64"]
        if not isinstance(encoded, str):
            raise ValueError("Invalid base64 text.")
        data = b64decode(encoded, validate=True)
    except ValueError as exc:
        raise ValueError(f"{name}: invalid embedded source bytes.") from exc
    if source["sha256"] != _checksum(data):
        raise ValueError(f"{name}: embedded source checksum mismatch.")
    return data


def replay_market_paths(path: str | Path) -> MarketPathSet:
    """Revalidate exact embedded market-path inputs without reading source files."""
    source = Path(path)
    snapshot = _document(
        load_json_without_duplicates(source.read_bytes()),
        Path(source.name),
        "lconrg.market-path-snapshot",
        {"manifest", "sources", "sha256"},
        set(),
    )
    payload = {key: value for key, value in snapshot.items() if key != "sha256"}
    if snapshot["sha256"] != _checksum(_json(payload).encode("ascii")):
        raise ValueError("Market-path snapshot checksum mismatch.")
    manifest = _manifest_name(snapshot["manifest"])
    sources = snapshot["sources"]
    if not isinstance(sources, dict) or len(sources) != 2:
        raise ValueError("Snapshot must contain the manifest and observations sources.")

    def read(name: str) -> bytes:
        if name not in sources:
            raise ValueError(f"Snapshot lacks source {name!r}.")
        return _snapshot_bytes(sources[name], name)

    return _load(manifest, read)

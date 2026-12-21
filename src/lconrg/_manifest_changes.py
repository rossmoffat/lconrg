"""Compare the selected member's declarations in two complete manifests."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from .portfolio import PortfolioEntry, _base_case, _object

_Field = tuple[str, ...]


@dataclass(frozen=True)
class _Declaration:
    value: object
    source: Path
    path: Path | None = None


def _record(
    declarations: dict[_Field, _Declaration],
    prefix: _Field,
    values: dict,
    source: Path,
    resolve_reference: Callable[[Path], Path],
) -> None:
    for field, value in values.items():
        path = None
        if prefix == ("markets",) or field in ("case_file", "market_data_csv"):
            if isinstance(value, str):
                path = resolve_reference(source.parent / value)
        declarations[(*prefix, field)] = _Declaration(value, source, path)


def _manifest_declarations(
    source: Path,
    member: dict,
    financial: dict,
    markets: dict,
    entry: PortfolioEntry,
    read_text: Callable[[Path], str],
    resolve_reference: Callable[[Path], Path],
) -> dict[_Field, _Declaration]:
    declarations: dict[_Field, _Declaration] = {}
    case, case_source = _base_case(member, source.parent, read_text)
    if case_source is not None:
        for section, values in case.items():
            _record(
                declarations,
                ("case_file", section),
                values,
                case_source,
                resolve_reference,
            )
    if entry.case is not None:
        _record(
            declarations, ("shared", "financial"), financial, source, resolve_reference
        )
    if entry.market is not None:
        _record(
            declarations,
            ("markets",),
            {entry.market: markets[entry.market]},
            source,
            resolve_reference,
        )
    _member_declarations(declarations, member, source, resolve_reference)
    if entry.field_origins is not None:
        _apply_split_origins(declarations, entry.field_origins)
    profile = entry.market_profile
    if profile is not None:
        market_source = Path(profile.source_name)
        for field, prices in profile.prices.items():
            value = {
                "prices": {str(year): price for year, price in prices.items()},
                "price_basis": profile.price_basis,
                "price_base_year": profile.price_base_year,
                "price_base_date": profile.price_base_date,
            }
            declarations[("effective_market", field)] = _Declaration(
                value, market_source
            )
    return declarations


def _apply_split_origins(
    declarations: dict[_Field, _Declaration], origins: Mapping[str, str]
) -> None:
    for path, declaration in declarations.items():
        field = ".".join(path[1:] if path[0] == "member" else path)
        if recorded := origins.get(field):
            declarations[path] = replace(declaration, source=Path(recorded))


def _member_declarations(
    declarations: dict[_Field, _Declaration],
    member: dict,
    source: Path,
    resolve_reference: Callable[[Path], Path],
) -> None:
    for section, values in member.items():
        if section == "annual_receipts":
            metadata = {key: value for key, value in values.items() if key != "streams"}
            _record(
                declarations, ("member", section), metadata, source, resolve_reference
            )
            streams = _object(values.get("streams", {}), "annual_receipts.streams")
            for stream, fields in streams.items():
                _record(
                    declarations,
                    ("member", section, "streams", stream),
                    _object(fields, "receipt stream"),
                    source,
                    resolve_reference,
                )
        elif isinstance(values, dict) and not values:
            declarations[("member", section)] = _Declaration(values, source)
        elif isinstance(values, dict):
            _record(
                declarations, ("member", section), values, source, resolve_reference
            )
        else:
            _record(
                declarations, ("member",), {section: values}, source, resolve_reference
            )


def _manifest_changes(
    base: dict[_Field, _Declaration], alternative: dict[_Field, _Declaration]
) -> list[dict]:
    changes = []
    base_sections = {path[:length] for path in base for length in range(1, len(path))}
    alt_sections = {
        path[:length] for path in alternative for length in range(1, len(path))
    }
    for path in sorted(base.keys() | alternative.keys()):
        left, right = base.get(path), alternative.get(path)
        # An empty section is a declaration. Expansion into fields is recorded
        # by those field additions or removals, rather than a section removal.
        if (left is None and path in base_sections) or (
            right is None and path in alt_sections
        ):
            continue
        # Inline assumptions retain their value when copied to another manifest.
        # A relative reference can point to a different input with the same text.
        if (
            left is not None
            and right is not None
            and left.value == right.value
            and left.path == right.path
        ):
            continue
        changes.append(
            {
                "field": ".".join(path),
                "field_path": list(path),
                "base_declared": left is not None,
                "alternative_declared": right is not None,
                "base": left.value if left is not None else None,
                "alternative": right.value if right is not None else None,
                "base_source": str(left.source) if left is not None else None,
                "alternative_source": str(right.source) if right is not None else None,
                "base_reference": str(left.path)
                if left is not None and left.path is not None
                else None,
                "alternative_reference": str(right.path)
                if right is not None and right.path is not None
                else None,
            }
        )
    return changes

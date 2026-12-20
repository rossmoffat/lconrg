"""Layer sparse portfolio edits before resolving the scenario inputs."""

from dataclasses import fields as schema_fields
from pathlib import Path
from typing import get_args

from .portfolio import _name, _object, _path
from .scenario import FinancialAssumptions, PlantSpec
from .shared_costs import SharedAnnualCosts

_MEMBER_SECTIONS = {
    "plant",
    "scenario",
    "financial",
    "dcf",
    "shared_annual_costs",
    "annual_receipts",
    "market",
}


_NULLABLE = {
    section: {
        field.name
        for field in schema_fields(schema)
        if type(None) in get_args(field.type)
    }
    for section, schema in (
        ("plant", PlantSpec),
        ("financial", FinancialAssumptions),
        ("shared_annual_costs", SharedAnnualCosts),
    )
}


def _check_value(value: object, field: str) -> None:
    if value is None:
        raise ValueError(f"{field} cannot be null in a sparse override.")
    if isinstance(value, dict):
        for key, item in value.items():
            _check_value(item, f"{field}.{key}")


def _fields(
    base: dict,
    patch: dict,
    section: str,
    origin: Path,
    edits: list[dict],
    *,
    inherited: dict | None = None,
    reference_root: Path | None = None,
) -> dict:
    """Replace one field at a time, leaving all field values indivisible."""
    existing = {**(inherited or {}), **base}
    updated = base.copy()
    for field, value in patch.items():
        key = f"{section}.{field}"
        if value is not None or field not in _NULLABLE.get(section, ()):
            _check_value(value, key)
        edits.append(
            {
                "field": key,
                "base_declared": field in existing,
                "base": existing.get(field),
                "alternative": value,
                "source": str(origin),
            }
        )
        if reference_root is not None and (
            section == "markets" or section == "scenario" and field == "market_data_csv"
        ):
            value = str(reference_root / _path(value))
        updated[field] = value
    return updated


def _receipt_fields(base: dict, patch: dict, origin: Path, edits: list[dict]) -> dict:
    updated = _fields(
        base,
        {k: v for k, v in patch.items() if k != "streams"},
        "annual_receipts",
        origin,
        edits,
    )
    if "streams" not in patch:
        return updated
    streams = _object(base.get("streams"), "annual_receipts.streams").copy()
    for name, fields in _object(patch["streams"], "annual_receipts.streams").items():
        label = f"annual_receipts.streams.{name}"
        if name not in streams:
            raise ValueError(f"Unknown receipt stream {name!r}.")
        fields = _object(fields, label)
        if "kind" in fields and fields["kind"] != streams[name].get("kind"):
            raise ValueError(f"{label}.kind cannot change in a sparse override.")
        streams[name] = _fields(streams[name], fields, label, origin, edits)
    updated["streams"] = streams
    return updated


def _shared_financial_patch(
    patch: dict, member: dict, changes: dict, case_file: dict
) -> dict:
    supplied = _object(patch.get("financial", {}), "overrides.financial")
    if supplied and "plant" not in member and not case_file:
        raise ValueError("Shared financial overrides require a plant-backed case.")
    original = _object(member.get("financial", {}), "financial")
    edits = _object(changes.get("financial", {}), "overrides.cases.financial")
    if overlap := supplied.keys() & (original.keys() | edits.keys()):
        raise ValueError(
            "Override shadowed shared financial fields on the case itself: "
            f"{', '.join(sorted(overlap))}."
        )
    return supplied


def _overlay(
    name: str,
    member: dict,
    case_file: dict,
    financial: dict,
    markets: dict,
    patch: dict,
    origin: Path,
    reference_root: Path,
) -> tuple[dict, dict, dict, dict | None, list[dict]]:
    _object(patch, "overrides", {"cases", "financial", "markets"})
    members = _object(patch.get("cases", {}), "overrides.cases")
    if unexpected := members.keys() - {name}:
        raise ValueError(
            f"Overrides must address the selected case {name!r}; "
            f"unexpected case IDs: {', '.join(sorted(unexpected))}."
        )
    changes = _object(
        members.get(name, {}), f"overrides.cases.{name}", _MEMBER_SECTIONS
    )
    edits: list[dict] = []
    amended = member.copy()
    inherited_financial = {**case_file.get("financial", {}), **financial}
    financial_patch = _shared_financial_patch(patch, member, changes, case_file)
    financial = _fields(
        financial,
        financial_patch,
        "financial",
        origin,
        edits,
        inherited=case_file.get("financial"),
    )
    case_file_plant = None
    for section, fields in changes.items():
        if section == "market":
            amended = _fields(amended, {section: _name(fields)}, "case", origin, edits)
            continue
        fields = _object(fields, f"overrides.{section}")
        if (
            section in {"dcf", "annual_receipts", "shared_annual_costs"}
            and section not in member
        ):
            raise ValueError(f"Cannot introduce {section} in a sparse override.")
        inherited = (
            inherited_financial
            if section == "financial"
            else case_file.get(section, {})
        )
        base_fields = _object(member.get(section, {}), section)
        if section == "plant" and "case_file" in member:
            _fields(base_fields, fields, section, origin, edits, inherited=inherited)
            case_file_plant = fields
        elif section == "annual_receipts":
            amended[section] = _receipt_fields(base_fields, fields, origin, edits)
        else:
            amended[section] = _fields(
                base_fields,
                fields,
                section,
                origin,
                edits,
                inherited=inherited,
                reference_root=reference_root,
            )

    market_patch = _object(patch.get("markets", {}), "overrides.markets", set(markets))
    if market_patch.keys() - {amended.get("market")}:
        raise ValueError("Override only the named market used by the selected case.")
    markets = _fields(
        markets, market_patch, "markets", origin, edits, reference_root=reference_root
    )
    if not edits:
        raise ValueError("Supply at least one override field.")
    return amended, financial, markets, case_file_plant, edits

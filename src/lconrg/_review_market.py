"""Resolve named review markets and retain the original source of each curve."""

import io
from collections.abc import Callable
from dataclasses import dataclass, replace
from os.path import normpath
from pathlib import Path

from ._split_case import _identifier, _reference, _section
from .market import MarketProfile, _check_coverage, _parse


@dataclass(frozen=True)
class _Curve:
    declared_in: str
    profile: MarketProfile

    def window(self, field: str, years: range) -> MarketProfile:
        prices = self.profile.prices[field]
        try:
            _check_coverage(prices, years, [field])
        except ValueError as exc:
            raise ValueError(f"{self.profile.source_name}: {exc}") from exc
        return replace(
            self.profile, prices={field: {year: prices[year] for year in years}}
        )

    def record(self) -> dict:
        return {
            "declared_in": self.declared_in,
            "file": self.profile.source_name,
            "price_basis": self.profile.price_basis,
            "price_base_year": self.profile.price_base_year,
            "price_base_date": self.profile.price_base_date,
        }


@dataclass(frozen=True)
class _Market:
    parent: str | None
    curves: dict[str, _Curve]
    files: list[str]


def _market_definitions(
    raw: object, path: Path, read: Callable[[Path], str]
) -> dict[str, _Market]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("markets must declare at least one named market.")
    resolved: dict[str, _Market] = {}
    pending: set[str] = set()

    def resolve(name: str) -> _Market:
        if name in resolved:
            return resolved[name]
        if name in pending:
            raise ValueError(f"Market inheritance cycle at {name!r}.")
        if name not in raw:
            raise ValueError(f"Unknown inherited market {name!r}.")
        pending.add(name)
        data = _section(raw[name], f"markets.{name}", {"files"}, {"inherits"})
        inherited: dict[str, _Curve] = {}
        parent = None
        if "inherits" in data:
            parent = _identifier(data["inherits"], f"markets.{name}.inherits")
            inherited = resolve(parent).curves
        files, local = _market_files(name, data["files"], path, read, parent is None)
        if parent is not None and (unknown := local.keys() - inherited.keys()):
            raise ValueError(
                f"Market {name!r} replaces unknown inherited curves: "
                f"{', '.join(sorted(unknown))}."
            )
        market = resolved[name] = _Market(parent, {**inherited, **local}, files)
        pending.remove(name)
        return market

    return {_identifier(name, "market ID"): resolve(name) for name in raw}


def _market_files(
    name: str, raw: object, path: Path, read: Callable[[Path], str], allow_empty: bool
) -> tuple[list[str], dict[str, _Curve]]:
    if not isinstance(raw, list) or (not raw and not allow_empty):
        raise ValueError(f"markets.{name}.files must list its local CSV paths.")
    curves: dict[str, _Curve] = {}
    files: list[str] = []
    for reference in raw:
        source = Path(normpath(_reference(reference, path, f"markets.{name}.files")))
        try:
            profile = _parse(io.StringIO(read(source), newline=""), None, str(source))
        except OSError as exc:
            raise ValueError(f"Market {name!r}: {exc}") from exc
        if overlap := profile.prices.keys() & curves.keys():
            raise ValueError(
                f"Market {name!r} defines {', '.join(sorted(overlap))} more than once."
            )
        files.append(str(source))
        curves.update(dict.fromkeys(profile.prices, _Curve(name, profile)))
    return files, curves

"""Round-trip ancillary state for same-browser refresh recovery."""

import json
from dataclasses import dataclass

from lconrg import Case

from .focus_drafts import _key, _peer_record, _read_peer, _theme_record
from .focus_import import CaseSource
from .portfolio import CaseKey, Portfolio


@dataclass(frozen=True)
class StudioContext:
    """Remember selection, palette and provenance without duplicating the workspace."""

    active: CaseKey
    delivery_year: int | None
    driver: str | None
    peer: tuple[CaseKey, Case, int] | None
    theme: dict[str, str]
    source_kind: str
    sources: dict[CaseKey, CaseSource]
    example: bool

    def to_bytes(self) -> bytes:
        """Encode browser-draft metadata kept alongside the server workspace."""
        return json.dumps(
            {
                "active": [self.active.technology_id, self.active.scenario_id],
                "delivery_year": self.delivery_year,
                "driver": self.driver,
                "peer": _peer_record(self.peer),
                "theme": self.theme,
                "source_kind": self.source_kind,
                "sources": [
                    [
                        key.technology_id,
                        key.scenario_id,
                        source.case_name,
                        source.market_name,
                        source.gas_from_market,
                    ]
                    for key, source in self.sources.items()
                ],
                "example": self.example,
            },
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()

    @classmethod
    def from_bytes(cls, data: bytes, opening: Portfolio) -> "StudioContext":
        """Decode server-generated metadata, without opening any source paths."""
        raw = json.loads(data)
        return cls(
            active=_key(*raw["active"]),
            delivery_year=raw["delivery_year"],
            driver=raw["driver"],
            peer=_read_peer(raw["peer"], opening),
            theme=_theme_record(raw["theme"]) or {},
            source_kind=raw["source_kind"],
            sources={
                _key(tech, scenario): CaseSource(case_name, market, gas)
                for tech, scenario, case_name, market, gas in raw["sources"]
            },
            example=bool(raw["example"]),
        )

import json
from hashlib import sha256

import pytest

from lconrg_app.focus_drafts import FocusDraft, dump_draft, load_draft
from lconrg_app.focus_examples import CCGT, ENGINES, STARTING_PAIR, example_portfolio
from lconrg_app.focus_import import CaseSource
from lconrg_app.snapshot import _canonical
from lconrg_app.studio_context import StudioContext


def _theme():
    return {
        "preset": "Corporate",
        "brand_primary": "#eeffee",
        "chart_secondary": "#654321",
    }


def test_palette_round_trips_and_previous_portable_draft_loads():
    opening = example_portfolio()
    draft = FocusDraft(
        opening, opening, opening, {CCGT, ENGINES}, STARTING_PAIR, theme=_theme()
    )
    encoded = dump_draft(draft)
    assert load_draft(encoded).theme == _theme()
    old = json.loads(encoded)
    old["payload"]["schema"] = "lconrg-focus-draft-1"
    del old["payload"]["theme"]
    old["sha256"] = sha256(_canonical(old["payload"])).hexdigest()
    loaded = load_draft(_canonical(old))
    assert loaded.active == STARTING_PAIR
    assert loaded.theme is None


def test_metadata_restores_peer_source_driver_and_palette():
    opening = example_portfolio()
    peer = opening.case_for(STARTING_PAIR)
    assert peer is not None
    metadata = StudioContext(
        STARTING_PAIR,
        2033,
        "carbon",
        (STARTING_PAIR, peer, 0),
        _theme(),
        "desnz",
        {STARTING_PAIR: CaseSource("ccgt.json", "market.csv", True)},
        False,
    )
    result = StudioContext.from_bytes(metadata.to_bytes(), opening)
    assert result == metadata


def test_unknown_palette_fields_rejected_before_portable_serialization():
    opening = example_portfolio()
    draft = FocusDraft(
        opening, opening, opening, {CCGT}, STARTING_PAIR, theme={"unexpected": "x"}
    )
    with pytest.raises(ValueError, match="Invalid draft theme"):
        dump_draft(draft)


def test_portable_draft_carries_dataset_and_per_case_provenance():
    opening = example_portfolio()
    sources = {
        STARTING_PAIR: CaseSource("ccgt.json", "market.csv", True, origin="desnz")
    }
    draft = FocusDraft(
        opening,
        opening,
        opening,
        {CCGT, ENGINES},
        STARTING_PAIR,
        source_kind="desnz",
        sources=sources,
    )
    restored = load_draft(dump_draft(draft))
    assert restored.source_kind == "desnz"
    assert restored.sources == sources
    assert not restored.example
    context = StudioContext(
        STARTING_PAIR, None, None, None, _theme(), "desnz", sources, False
    )
    assert StudioContext.from_bytes(context.to_bytes(), opening).sources == sources


def test_portable_draft_provenance_is_not_a_file_reference():
    opening = example_portfolio()
    draft = FocusDraft(
        opening,
        opening,
        opening,
        {CCGT},
        STARTING_PAIR,
        source_kind="uploaded",
        sources={STARTING_PAIR: CaseSource("../../private.json")},
    )
    with pytest.raises(ValueError, match="filename"):
        dump_draft(draft)

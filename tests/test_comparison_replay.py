"""Exercise offline replay of comparisons from their original source bytes."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import capture_comparison_replay, compare_measures, load_replay
from lconrg.cli import main

from .test_refresh import CAPACITY, MEASURES, SAMPLE, save


def _curve(path, price):
    path.write_bytes(
        (
            "\ufeffyear,price_basis,price_base_year,fuel_price_gbp_per_mwh\r\n"
            + "".join(f"{year},real,2026,{price}\r\n" for year in range(2030, 2055))
        ).encode("utf-8")
    )


def _inputs(root, mode):
    raw = json.loads(SAMPLE.read_bytes())
    member = raw["cases"]["ccgt"]
    case = {
        "plant": member.pop("plant"),
        "scenario": member.pop("scenario"),
        "financial": {},
    }
    del case["scenario"]["fuel_price_gbp_per_mwh"]
    case["scenario"]["market_data_csv"] = "forecast.csv"
    source = save(root / "plant" / "case.json", case)
    _curve(source.with_name("forecast.csv"), 24)
    member["case_file"] = "../plant/case.json"
    base = save(root / "base" / "manifest.json", raw)
    if mode == "overrides":
        alt = save(
            root / "alternative" / "override.json",
            {"cases": {"ccgt": {"scenario": {"market_data_csv": "forecast.csv"}}}},
        )
    else:
        member["scenario"] = {"market_data_csv": "forecast.csv"}
        alt = save(root / "alternative" / "manifest.json", raw)
    _curve(alt.with_name("forecast.csv"), 25)
    return base, alt


@pytest.mark.parametrize(
    "mode,flag", [("overrides", "--overrides"), ("compare", "--compare")]
)
def test_offline_comparison_preserves_sources_basis_options_and_bytes(
    tmp_path, mode, flag, monkeypatch
):
    original = tmp_path / "original"
    base, alternative = _inputs(original, mode)
    offline = tmp_path / "offline"
    offline.mkdir()
    runner = CliRunner()
    monkeypatch.chdir(original)
    base_label, alt_label = (
        base.relative_to(original),
        alternative.relative_to(original),
    )
    options = {
        mode: alt_label,
        "measures": MEASURES,
        "quote_basis": "indexed",
        **CAPACITY,
    }
    capture, document = capture_comparison_replay(base_label, **options)
    expected = compare_measures(base_label, **options)
    assert capture.comparison.to_dict() == expected
    public = capture.comparison.to_dict()
    public["base"]["quote"]["rate_per_kw_year"] = 99
    assert capture.comparison.to_dict() == expected
    snapshot = offline / "snapshot.json"
    audit = offline / "original.csv"
    args = [
        "portfolio",
        str(base_label),
        flag,
        str(alt_label),
        "--replay-manifest",
        str(snapshot),
        "--audit-csv",
        str(audit),
        "--quote-basis",
        "indexed",
        "--target",
        CAPACITY["target"],
        "--start-year",
        "2030",
        "--term-years",
        "15",
        "--json",
    ]
    for measure in MEASURES:
        args.extend(("--measure", measure))
    initial = runner.invoke(main, args)
    assert initial.exit_code == 0, initial.output
    assert json.loads(initial.output) == expected
    assert json.loads(snapshot.read_text()) == json.loads(document)
    recorded = json.loads(document)
    assert recorded["schema_version"] == 3
    assert recorded["request"]["options"]["quote_basis"] == "indexed"
    assert any(
        str(record["text"]).startswith("\ufeff")
        for record in recorded["sources"].values()
    )
    assert len(recorded["sources"]) == (5 if mode == "overrides" else 6)

    for path in original.rglob("*"):
        if path.is_file():
            path.unlink()
    monkeypatch.chdir(offline)
    replay = load_replay("snapshot.json")
    assert replay.comparison.to_dict() == expected
    replay.comparison.write_audit_csv("python.csv")
    cli = runner.invoke(
        main, ["replay", "snapshot.json", "--json", "--audit-csv", "cli.csv"]
    )
    assert cli.exit_code == 0, cli.output
    assert cli.output == initial.output
    assert (
        Path("python.csv").read_bytes()
        == Path("cli.csv").read_bytes()
        == audit.read_bytes()
    )
    assert not replay.entries and replay.measure is None
    assert "index_reference_year" in replay.comparison.to_dict()["base"]["quote"]


def test_complete_comparison_replays_reference_labels_without_original_symlinks(
    tmp_path, monkeypatch
):
    base, alternative = _inputs(tmp_path, "compare")
    relative = alternative.with_name("forecast.csv")
    moved = relative.with_name("archived.csv")
    relative.rename(moved)
    relative.symlink_to(moved)
    _, document = capture_comparison_replay(base, compare=alternative)
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(document, encoding="utf-8")
    relative.unlink()
    moved.unlink()

    def denied(_path, *_args, **_kwargs):
        raise AssertionError(
            "Replay consulted the live filesystem to resolve an original reference"
        )

    monkeypatch.setattr(Path, "resolve", denied)
    replay = load_replay(snapshot)
    differences = replay.comparison.to_dict()["assumptions_changed"]
    change = next(
        row
        for row in differences
        if row["field_path"] == ["member", "scenario", "market_data_csv"]
    )
    assert change["alternative_reference"] == str(moved)


def test_snapshot_rejects_modified_embedded_curve(tmp_path):
    base, other = _inputs(tmp_path, "overrides")
    _, document = capture_comparison_replay(base, overrides=other)
    edited = json.loads(document)
    source = str(other.with_name("forecast.csv"))
    edited["sources"][source]["text"] = edited["sources"][source]["text"].replace(
        ",25", ",99"
    )
    snapshot = save(tmp_path / "edited.json", edited)
    with pytest.raises(ValueError, match="Source checksum mismatch"):
        load_replay(snapshot)


def test_comparison_capture_keeps_inputs_and_atomic_exports(tmp_path):
    base, alternative = _inputs(tmp_path, "compare")
    initial = {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    }
    snapshot, audit = tmp_path / "snapshot.json", tmp_path / "existing.csv"
    audit.write_text("occupied", encoding="utf-8")
    runner = CliRunner()
    blocked = runner.invoke(
        main,
        [
            "portfolio",
            str(base),
            "--compare",
            str(alternative),
            "--replay-manifest",
            str(snapshot),
            "--audit-csv",
            str(audit),
        ],
    )
    assert blocked.exit_code != 0
    assert not snapshot.exists() and audit.read_text() == "occupied"
    assert all(path.read_bytes() == before for path, before in initial.items())
    assert not list(tmp_path.glob(".*.tmp"))

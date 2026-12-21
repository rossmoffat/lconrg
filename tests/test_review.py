import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import capture_review, preview_review, replay_review
from lconrg.cli import main

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SAMPLE = SAMPLES / "review" / "plants.review.json"
FUEL = "fuel_price_gbp_per_mwh"
CARBON = "carbon_price_gbp_per_tonne"


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def review_path(tmp_path):
    for name in ("review", "split-case"):
        shutil.copytree(SAMPLES / name, tmp_path / name)
    return tmp_path / "review" / SAMPLE.name


def rows(plan):
    return {row["id"]: row for row in plan["runs"]}


def invoke(*args):
    return CliRunner().invoke(main, ["review", *map(str, args)])


def checksum(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def test_synthetic_review_orders_runs_and_preserves_curves_and_defaults():
    plan = preview_review(SAMPLE)
    assert plan == preview_review(SAMPLE)
    assert Counter(row["status"] for row in plan["runs"]) == {
        "planned": 10,
        "unsupported": 20,
        "skipped": 6,
    }
    expected_ids = [
        f"{asset}/{variant}/{market}/{hurdle}/{measure}"
        for asset, variants in (("ccgt", ["base", "delayed"]), ("wind", ["base"]))
        for variant in variants
        for market in ("central", "high-gas")
        for hurdle in ("plant", "common-real")
        for measure in ("lcoe", "project-npv", "capacity-break-even")
    ]
    assert [row["id"] for row in plan["runs"]] == expected_ids
    keyed = rows(plan)
    base = keyed["ccgt/base/central/plant/lcoe"]
    delayed = keyed["ccgt/delayed/high-gas/plant/lcoe"]
    assert base["resolved"]["plant"]["capital_cost_gbp"] == {
        "2026": 6_000_000,
        "2027": 4_000_000,
    }
    assert delayed["resolved"]["plant"]["capital_cost_gbp"] == {"2028": 11_000_000}
    assert delayed["resolved"]["plant"]["start_year"] == 2029
    assert (
        delayed["resolved"]["financial"]["dated"]["first_operating_date"]
        == "2029-07-01"
    )
    assert (
        delayed["resolved"]["financial"]["dated"]["inflation_actuals"]["vintage"]
        == "synthetic-review"
    )
    assert delayed["overrides"][1]["field"] == "plant.capital_cost_gbp"
    assert (
        delayed["overrides"][1]["base"] == base["resolved"]["plant"]["capital_cost_gbp"]
    )
    assert delayed["field_origins"]["plant.capital_cost_gbp"] == SAMPLE.name
    assert base["hurdle"] == {
        "discount_rate": 0.10,
        "discount_rate_basis": "nominal",
        "source": "plants/ccgt.plant.json",
        "basis_source": "plants/ccgt.plant.json",
    }
    benchmark = keyed["ccgt/base/central/common-real/lcoe"]
    assert benchmark["hurdle"]["discount_rate"] == 0.07
    assert benchmark["hurdle"]["discount_rate_basis"] == "real"
    assert benchmark["hurdle"]["source"] == SAMPLE.name
    assert benchmark["resolved"]["plant"] == base["resolved"]["plant"]
    assert delayed["curves"][FUEL]["prices"] == {"2029": 44}
    assert delayed["curves"][FUEL]["price_base_date"] == "2026-12"
    assert delayed["curves"][CARBON]["file"] == "curves/central.csv"
    assert delayed["curves"][CARBON]["prices"] == {"2029": 27}
    assert delayed["curves"][CARBON]["price_basis"] == "nominal"
    assert plan["markets"]["high-gas"]["inherits"] == "central"
    assert plan["markets"]["high-gas"]["curves"][CARBON]["declared_in"] == "central"
    wind = keyed["wind/base/high-gas/plant/lcoe"]
    assert wind["status"] == "skipped"
    assert wind["hurdle"]["discount_rate_basis"] == "real"
    assert "No changed market curve" in wind["reason"]
    assert keyed["ccgt/delayed/high-gas/plant/project-npv"]["status"] == "unsupported"


def test_cli_snapshot_replays_offline_and_detects_changed_sources(
    review_path, tmp_path
):
    snapshot_path = tmp_path / "review.snapshot"
    cli = invoke(review_path, "--snapshot", snapshot_path)
    assert cli.exit_code == 0, cli.output
    captured = capture_review(review_path)
    assert captured == read_json(snapshot_path)
    assert json.loads(cli.output) == captured["plan"]
    source = captured["sources"]["curves/central.csv"]
    assert (
        source["text"].encode("utf-8")
        == (review_path.parent / "curves/central.csv").read_bytes()
    )
    assert (
        checksum(source["text"])
        == captured["plan"]["source_hashes"]["curves/central.csv"]
    )
    review_path.parent.rename(tmp_path / "moved")
    (tmp_path / "split-case").rename(tmp_path / "moved-split-case")
    assert replay_review(snapshot_path) == captured["plan"]
    replay = invoke(snapshot_path, "--replay")
    assert replay.exit_code == 0, replay.output
    assert replay.output == cli.output
    assert invoke(snapshot_path, "--replay", "--snapshot", snapshot_path).exit_code == 2

    source["text"] += "\n"
    write_json(snapshot_path, captured)
    with pytest.raises(ValueError, match="snapshot checksum"):
        replay_review(snapshot_path)
    payload = {key: value for key, value in captured.items() if key != "sha256"}
    captured["sha256"] = checksum(json.dumps(payload, sort_keys=True))
    write_json(snapshot_path, captured)
    with pytest.raises(ValueError, match="Source checksum"):
        replay_review(snapshot_path)


def test_missing_gas_and_distinct_window_coverage(review_path):
    gas = review_path.parent / "curves/high-gas.csv"
    gas.write_text(gas.read_text().replace("2029,real,2026-12,44\n", ""))
    keyed = rows(preview_review(review_path))
    assert keyed["ccgt/base/high-gas/plant/lcoe"]["status"] == "planned"
    delayed = keyed["ccgt/delayed/high-gas/plant/lcoe"]
    assert delayed["status"] == "error"
    assert "Missing operating year 2029" in delayed["reason"]
    assert delayed["hurdle"]["discount_rate"] == 0.10
    assert keyed["wind/base/high-gas/plant/lcoe"]["status"] == "skipped"
    assert invoke(review_path).exit_code == 1

    review = read_json(review_path)
    review["markets"] = {"central": {"files": []}}
    write_json(review_path, review)
    keyed = rows(preview_review(review_path))
    assert (
        "Missing required market curve"
        in keyed["ccgt/base/central/plant/lcoe"]["reason"]
    )
    assert keyed["wind/base/central/plant/lcoe"]["status"] == "planned"

    review["assets"]["ccgt"]["required_curves"] = []
    write_json(review_path, review)
    reason = rows(preview_review(review_path))["ccgt/base/central/plant/lcoe"]["reason"]
    assert "requires a fuel price" in reason


def test_missing_receipts_replay_and_lcoe_only(review_path, tmp_path):
    receipt = review_path.parent / "curves/receipts.csv"
    receipt.unlink()
    cli = invoke(review_path, "--snapshot", tmp_path / "failed.snapshot")
    assert cli.exit_code == 1
    keyed = rows(json.loads(cli.output))
    assert keyed["ccgt/base/central/plant/lcoe"]["status"] == "planned"
    npv = keyed["ccgt/base/central/plant/project-npv"]
    assert npv["status"] == "error"
    assert "curves/receipts.csv" in npv["reason"]
    assert replay_review(tmp_path / "failed.snapshot") == json.loads(cli.output)

    review = read_json(review_path)
    review["measures"] = ["lcoe"]
    write_json(review_path, review)
    scenario = review_path.parent / "scenarios/ccgt.scenario.json"
    declaration = read_json(scenario)
    declaration["revenue_sources"] = None
    write_json(scenario, declaration)
    lcoe = invoke(review_path)
    assert lcoe.exit_code == 0, lcoe.output
    assert "curves/receipts.csv" not in json.loads(lcoe.output)["source_hashes"]


def test_missing_named_receipt_and_swapped_sources(review_path):
    review = read_json(review_path)
    review["assets"]["ccgt"]["capacity_target"] = "unknown-capacity"
    write_json(review_path, review)
    plan = rows(preview_review(review_path))
    assert plan["ccgt/base/central/plant/project-npv"]["status"] == "unsupported"
    assert (
        "Unknown capacity stream"
        in plan["ccgt/base/central/plant/capacity-break-even"]["reason"]
    )

    scenario = review_path.parent / "scenarios/ccgt.scenario.json"
    declaration = read_json(scenario)
    declaration["revenue_sources"]["merchant"] = "../curves/capacity.csv"
    declaration["revenue_sources"]["capacity"] = "../curves/merchant.csv"
    write_json(scenario, declaration)
    (review_path.parent / "curves/capacity.csv").write_text(
        "year,price_basis,price_base_year,capacity_gbp_per_kw_year\n2028,nominal,,20\n2029,nominal,,20\n"
    )
    (review_path.parent / "curves/merchant.csv").write_text(
        "year,price_basis,price_base_year,merchant_gbp_per_mwh\n2028,nominal,,80\n2029,nominal,,81\n"
    )
    row = rows(preview_review(review_path))["ccgt/base/central/plant/project-npv"]
    assert row["status"] == "error"
    assert "revenue_sources.merchant binds" in row["reason"]


def test_actual_consumption_and_unchanged_market_prices(review_path):
    review = read_json(review_path)
    review["assets"]["wind"]["required_curves"] = [CARBON]
    review["markets"]["same"] = {"inherits": "central", "files": ["curves/central.csv"]}
    write_json(review_path, review)
    keyed = rows(preview_review(review_path))
    assert keyed["wind/base/central/plant/lcoe"]["curves"] == {}
    assert keyed["ccgt/base/same/plant/lcoe"]["status"] == "skipped"

    review["assets"]["wind"]["variants"] = {"idle": {"scenario": {"load_factor": 0}}}
    write_json(review_path, review)
    keyed = rows(preview_review(review_path))
    assert keyed["wind/idle/high-gas/plant/lcoe"]["status"] == "error"


def test_central_can_bind_separate_files_with_distinct_bases(review_path):
    review = read_json(review_path)
    review["markets"]["central"]["files"] = ["curves/gas.csv", "curves/carbon.csv"]
    write_json(review_path, review)
    for name, title, metadata, prices in (
        ("gas", FUEL, "nominal,", (25, 26)),
        ("carbon", CARBON, "real,2026", (25, 27)),
    ):
        (review_path.parent / f"curves/{name}.csv").write_text(
            f"year,price_basis,price_base_year,{title}\n"
            f"2028,{metadata},{prices[0]}\n2029,{metadata},{prices[1]}\n"
        )
    row = rows(preview_review(review_path))["ccgt/delayed/high-gas/plant/lcoe"]
    assert row["status"] == "planned"
    assert row["curves"][CARBON]["price_base_year"] == 2026
    assert row["curves"][CARBON]["file"] == "curves/carbon.csv"


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("duplicate", "defines .* more than once"),
        ("cycle", "inheritance cycle"),
        ("unresolved", "Unknown inherited market"),
        ("mixed", "inconsistent price_basis"),
        ("unknown-curve", "replaces unknown inherited curves"),
        ("no-weights", "unexpected fields weights"),
        ("bad-encoding", "must be UTF-8"),
    ],
)
def test_market_and_source_rejections(review_path, case, message):
    review = read_json(review_path)
    if case == "duplicate":
        review["markets"]["central"]["files"] *= 2
    elif case == "cycle":
        review["markets"]["central"]["inherits"] = "high-gas"
    elif case == "unresolved":
        review["markets"]["high-gas"]["inherits"] = "missing"
    elif case == "mixed":
        source = review_path.parent / "curves/central.csv"
        source.write_text(source.read_text().replace("2029,nominal,", "2029,real,2026"))
    elif case == "unknown-curve":
        review["markets"]["central"]["files"] = []
    elif case == "no-weights":
        review["markets"]["central"]["weights"] = [0.5]
    else:
        (review_path.parent / "plants/ccgt.plant.json").write_bytes(b"\xff")
    write_json(review_path, review)
    with pytest.raises(ValueError, match=message):
        preview_review(review_path)


def test_existing_split_market_must_be_explicitly_moved_into_review(review_path):
    scenario = review_path.parent / "scenarios/ccgt.scenario.json"
    declaration = read_json(scenario)
    declaration.update(market="central", markets={"central": "../curves/central.csv"})
    write_json(scenario, declaration)
    row = rows(preview_review(review_path))["ccgt/base/central/plant/lcoe"]
    assert row["status"] == "error"
    assert "single-file market selection" in row["reason"]

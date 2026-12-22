import hashlib
import json
import shutil
from collections import Counter
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import (
    calculate_lcoe,
    capture_review,
    execute_review,
    load_case,
    preview_review,
    replay_review,
)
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
        "planned": 30,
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
    assert keyed["ccgt/delayed/high-gas/plant/project-npv"]["status"] == "planned"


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
    assert plan["ccgt/base/central/plant/project-npv"]["status"] == "planned"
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


def test_execute_matches_plan_and_preserves_plant_rows(review_path):
    preview = preview_review(review_path)
    execution = execute_review(review_path)
    assert execution["format"] == "lconrg.review-execution"
    assert [item["id"] for item in preview["runs"]] == [
        item["id"] for item in execution["runs"]
    ]
    for proposed, actual in zip(preview["runs"], execution["runs"], strict=True):
        if proposed["status"] == "planned":
            assert actual["status"] == "calculated"
            assert {**actual, "status": "planned"} == proposed | {
                "result": actual["result"]
            }
        else:
            assert actual == proposed

    request = read_json(review_path)
    request.pop("benchmark")
    write_json(review_path, request)
    assert execute_review(review_path)["runs"] == [
        row for row in execution["runs"] if row["hurdle_label"] == "plant"
    ]

    quote = rows(execution)["ccgt/delayed/high-gas/plant/capacity-break-even"]["result"]
    assert quote["npv"] == pytest.approx(-9_189_481.30920682, abs=0.005)
    assert quote["quote"]["repriced_npv"] == pytest.approx(0, abs=0.005)
    assert quote["quote"]["rate_per_kw_year"] == pytest.approx(
        468.441876065847, abs=1e-10
    )
    first, last = quote["quote"]["settlements"]
    assert first["settlement_date"] == "2029-01-31"
    assert first["service_year"] == 2028
    assert first["replacement_cash"] == pytest.approx(
        quote["quote"]["rate_per_kw_year"] * 25_000, abs=0.005
    )
    assert last["settlement_date"] == "2030-01-31"
    assert not last["in_window"]
    assert last["retained_forecast_cash"] == 525_000


def test_review_lcoe_reporting_matches_single_case_api(review_path, tmp_path):
    execution = rows(execute_review(review_path))
    case_path = tmp_path / "resolved.case.json"
    calculated = [
        row
        for row in execution.values()
        if row["measure"] == "lcoe" and row["status"] == "calculated"
    ]
    assert len(calculated) == 10
    for row in calculated:
        write_json(
            case_path,
            {key: row["resolved"][key] for key in ("plant", "scenario", "financial")},
        )
        case = load_case(case_path)
        direct = calculate_lcoe(case.plant, case.scenario, case.financial)
        assert direct.tariffs is not None
        reported = row["result"]
        assert reported["tariffs"] == asdict(direct.tariffs)
        assert reported["lcoe_gbp_per_mwh"] == direct.lcoe_gbp_per_mwh
        assert reported["cost_breakdown_gbp_per_mwh"] == (
            direct.cost_breakdown_gbp_per_mwh.to_dict()
        )
        assert reported["annualised_fixed_cost_gbp_per_kw_year"] == (
            direct.annualised_fixed_cost_gbp_per_kw_year
        )

    for variant in ("base", "delayed"):
        for hurdle in ("plant", "common-real"):
            central = execution[f"ccgt/{variant}/central/{hurdle}/lcoe"]["result"]
            stress = execution[f"ccgt/{variant}/high-gas/{hurdle}/lcoe"]["result"]
            assert stress["lcoe_gbp_per_mwh"] > central["lcoe_gbp_per_mwh"]
            assert (
                stress["annualised_fixed_cost_gbp_per_kw_year"]
                == (central["annualised_fixed_cost_gbp_per_kw_year"])
            )
            skip = execution[f"wind/base/high-gas/{hurdle}/lcoe"]
            assert skip["status"] == "skipped"
            assert "result" not in skip


@pytest.mark.parametrize(
    ("asset", "variant", "market", "hurdle", "rate", "real"),
    [
        ("ccgt", "delayed", "high-gas", "plant", 0.10, False),
        ("ccgt", "delayed", "high-gas", "common-real", 0.07, True),
        ("wind", "base", "central", "plant", 0.06, True),
        ("wind", "base", "central", "common-real", 0.07, True),
    ],
)
def test_review_lcoe_reporting_reconciles_dated_inputs(
    review_path, asset, variant, market, hurdle, rate, real
):
    request = read_json(review_path)
    request["measures"] = ["lcoe"]
    request["dated"]["reporting_price_date"] = "2026-11"
    request["dated"]["inflation_actuals"]["months"].update(
        {"2026-11": 98, **{f"2027-{month:02d}": 105 for month in range(1, 13)}}
    )
    write_json(review_path, request)
    gas = review_path.parent / "curves/high-gas.csv"
    gas.write_text(gas.read_text().replace("2026-12", "2028-06"))
    wind = review_path.parent / "plants/wind.plant.json"
    wind_data = read_json(wind)
    wind_data["plant"]["residual_value_gbp"] = {"2028": 20_000}
    write_json(wind, wind_data)

    result = rows(execute_review(review_path))[
        f"{asset}/{variant}/{market}/{hurdle}/lcoe"
    ]["result"]
    tariffs = result["tariffs"]
    valuation = date(2026, 12, 31)

    def discount(year, cpi):
        days = (date(year, 12, 31) - valuation).days
        return (1 + rate) ** (-days / 365.25) * (100 / cpi if real else 1)

    if asset == "ccgt":
        fraction = 184 / 365
        payment_cpi = 105 * 1.02**2
        gas_base = 105 * 1.02**0.5
        df = discount(2029, payment_cpi)
        capex_pv = 11_000_000 * discount(2028, 105 * 1.02)
        fixed_pv = 400_000 * fraction * df
        fuel_pv = 200_000 * fraction * 44 * payment_cpi / gas_base * df
        carbon_pv = 20_000 * fraction * 27 * df
        other_pv = (100_000 + 20_000 * 5) * fraction * df
        cost = capex_pv + fixed_pv + fuel_pv + carbon_pv + other_pv
        generation = 100_000 * fraction
        fuel_audit = next(
            item
            for item in result["inflation_audit"]
            if "fuel_gbp" in item["cost_lines"]
        )
        assert fuel_audit["base_cpi_source"] == "forecast"
        assert fuel_audit["payment_cpi_source"] == "forecast"
        assert fuel_audit["price_base_month"] == "2028-06"
        assert fuel_audit["base_cpi"] == pytest.approx(gas_base, rel=0, abs=1e-12)
    else:
        fraction = 1
        payment_cpi = 105 * 1.02
        df = discount(2028, payment_cpi)
        capex_pv = 8_000_000 * 105 / 100 * discount(2027, 105)
        fixed_pv = 200_000 * payment_cpi / 100 * df
        residual_pv = -20_000 * payment_cpi / 100 * df
        cost = capex_pv + fixed_pv + residual_pv
        generation = 160_000
        assert result["cost_breakdown_gbp_per_mwh"]["residual_value_gbp"] == (
            pytest.approx(residual_pv / (generation * df), rel=0, abs=1e-10)
        )
        assert all(
            item["base_cpi_source"] == "actual" for item in result["inflation_audit"]
        )

    flat_weight = generation * df
    indexed_weight = flat_weight * payment_cpi / 98
    assert tariffs["reporting_price_date"] == "2026-11"
    assert tariffs["discounted_cost_gbp"] == pytest.approx(cost, rel=0, abs=0.005)
    assert tariffs["flat_revenue_weight_mwh"] == pytest.approx(
        flat_weight, rel=0, abs=1e-9
    )
    assert tariffs["indexed_revenue_weight_mwh"] == pytest.approx(
        indexed_weight, rel=0, abs=1e-9
    )
    assert tariffs["flat_nominal_gbp_per_mwh"] == result["lcoe_gbp_per_mwh"]
    assert sum(result["cost_breakdown_gbp_per_mwh"].values()) == pytest.approx(
        result["lcoe_gbp_per_mwh"], rel=0, abs=1e-10
    )
    for quote, weight in (
        (tariffs["flat_nominal_gbp_per_mwh"], flat_weight),
        (tariffs["inflation_linked_gbp_per_mwh"], indexed_weight),
    ):
        assert quote == pytest.approx(cost / weight, rel=0, abs=1e-10)
        assert quote * weight == pytest.approx(cost, rel=0, abs=0.005)
    assert result["annualised_fixed_cost_gbp_per_kw_year"] == pytest.approx(
        (capex_pv + fixed_pv) / (100_000 * fraction * df), rel=0, abs=1e-10
    )


def test_execution_replay_checks_runtime_and_recomputes_audit(review_path, tmp_path):
    path = tmp_path / "execution.snapshot.json"
    cli = invoke(review_path, "--execute", "--snapshot", path)
    assert cli.exit_code == 0, cli.output
    snapshot = read_json(path)
    assert snapshot == capture_review(review_path, execute=True)
    assert (
        json.loads(cli.output) == snapshot["execution"] == execute_review(review_path)
    )
    assert snapshot["schema_version"] == 2
    assert snapshot["request"] == {"review_file": review_path.name, "execute": True}
    review_path.parent.rename(tmp_path / "moved-review")
    (tmp_path / "split-case").rename(tmp_path / "moved-split-case")
    assert invoke(path, "--replay").output == cli.output
    assert replay_review(path) == snapshot["execution"]

    def rewrite():
        payload = {key: value for key, value in snapshot.items() if key != "sha256"}
        snapshot["sha256"] = checksum(json.dumps(payload, sort_keys=True))
        write_json(path, snapshot)

    original_runtime = snapshot["runtime"]["python"]
    snapshot["runtime"]["python"] = "0.0.0"
    rewrite()
    with pytest.raises(ValueError, match="recorded LCONRG code and runtime"):
        replay_review(path)
    snapshot["runtime"]["python"] = original_runtime
    tariffs = rows(snapshot["execution"])["ccgt/base/central/plant/lcoe"]["result"][
        "tariffs"
    ]
    original_quote = tariffs["inflation_linked_gbp_per_mwh"]
    tariffs["inflation_linked_gbp_per_mwh"] += 1
    rewrite()
    with pytest.raises(ValueError, match="recorded execution"):
        replay_review(path)
    tariffs["inflation_linked_gbp_per_mwh"] = original_quote
    capacity = rows(snapshot["execution"])[
        "ccgt/base/central/plant/capacity-break-even"
    ]
    capacity["result"]["quote"]["settlements"][0]["replacement_pv"] = 0
    rewrite()
    with pytest.raises(ValueError, match="recorded execution"):
        replay_review(path)


def test_legacy_review_plan_snapshot_still_replays(review_path, tmp_path):
    request = read_json(review_path)
    request["measures"] = ["lcoe"]
    for asset in request["assets"].values():
        asset.pop("capacity_quote")
    write_json(review_path, request)
    snapshot = capture_review(review_path)
    payload = {key: snapshot[key] for key in ("format", "plan", "sources")}
    payload["schema_version"] = 1
    path = tmp_path / "legacy.snapshot.json"
    write_json(
        path, {**payload, "sha256": checksum(json.dumps(payload, sort_keys=True))}
    )
    assert replay_review(path) == snapshot["plan"]


def test_real_hurdle_preflight_validates_late_settlement_cpi(review_path):
    review = read_json(review_path)
    review.pop("benchmark")
    review["assets"].pop("ccgt")
    review["markets"].pop("high-gas")
    review["dated"]["inflation_forecast"] = {"2027": 0.02, "2028": 0.02}
    write_json(review_path, review)
    plan = preview_review(review_path)["runs"]
    results = execute_review(review_path)["runs"]
    assert plan[0]["status"] == "planned"
    assert results[0]["status"] == "calculated"
    assert plan[1:] == results[1:]
    assert all(
        row["status"] == "error" and "does not cover 2029" in row["reason"]
        for row in plan[1:]
    )


def test_review_rejects_legacy_inline_market_pointer(review_path):
    scenario_path = review_path.parent / "scenarios/ccgt.scenario.json"
    scenario = read_json(scenario_path)
    scenario["scenario"]["market_data_csv"] = "../curves/central.csv"
    write_json(scenario_path, scenario)
    plan = preview_review(review_path)
    row = rows(plan)["ccgt/base/central/plant/lcoe"]
    assert row["status"] == "error"
    assert (
        "scenario.market_data_csv conflicts with review market bindings"
        in row["reason"]
    )
    assert rows(execute_review(review_path))[row["id"]] == row

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import calculate_measure, compare_measures
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/portfolio/named-capacity.json"
OVERRIDES = SAMPLE.parent / "refresh"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def override(tmp_path, sections):
    return save(tmp_path / "edits.json", {"cases": {"ccgt": sections}})


def annual(report, side):
    return {row["year"]: row for row in report[side]["annual_cashflows"]}


def npv(report):
    return report["measures"]["project-npv"]


def test_fuel_complete_replacement_and_cli_parity(tmp_path):
    changes = OVERRIDES / "fuel.json"
    base_before, changes_before = SAMPLE.read_bytes(), changes.read_bytes()
    report = compare_measures(SAMPLE, overrides=changes)

    standalone = json.loads(base_before)
    replacement = json.loads(changes_before)["cases"]["ccgt"]["scenario"]
    standalone["cases"]["ccgt"]["scenario"].update(replacement)
    alternative = save(tmp_path / "complete.json", standalone)
    complete = compare_measures(SAMPLE, compare=alternative)

    for result in (report, complete):
        assert (
            result["alternative"]["annual_cashflows"]
            == calculate_measure(alternative, measure="project-npv").to_dict()[
                "annual_cashflows"
            ]
        )
        assert npv(result)["base"] == pytest.approx(
            122_518_603.97740033, abs=1e-6, rel=0
        )
        assert npv(result)["alternative"] == pytest.approx(
            57_536_932.58961825, abs=1e-6
        )
        assert npv(result)["delta"] == pytest.approx(
            -64_981_671.38778207, abs=1e-6, rel=0
        )
        base, updated = annual(result, "base"), annual(result, "alternative")
        for year in range(2030, 2055):
            assert updated[year]["generation_mwh"] == 3_348_072
            assert updated[year]["revenue"] == base[year]["revenue"]
            assert updated[year]["operating_costs"] - base[year][
                "operating_costs"
            ] == pytest.approx(6_087_403.636363636, abs=1e-7, rel=0)
        assert updated[2042]["major_maintenance"] == 25_000_000
        assert updated[2055]["decommissioning"] == 15_000_000
    for flag, path, expected in (
        ("--overrides", changes, report),
        ("--compare", alternative, complete),
    ):
        cli = CliRunner().invoke(
            main, ["portfolio", str(SAMPLE), flag, str(path), "--json"]
        )
        assert cli.exit_code == 0, cli.output
        assert json.loads(cli.output) == expected
    assert report["assumptions_changed"][0]["base"] == 24
    assert (
        report["assumptions_changed"][0]["alternative"]
        == replacement["fuel_price_gbp_per_mwh"]
    )
    assert SAMPLE.read_bytes() == base_before
    assert changes.read_bytes() == changes_before


def test_capex_shift_keeps_guard_and_compares_on_declared_horizon(tmp_path):
    changes = OVERRIDES / "capex.json"
    report = compare_measures(SAMPLE, overrides=changes)
    left, right = annual(report, "base"), annual(report, "alternative")
    assert left[2028]["capex"] == 200_000_000
    assert 2028 not in right
    assert right[2029]["capex"] == 200_000_000
    assert right[2030]["capex"] == 280_000_000
    assert sum(row["capex"] for row in left.values()) == 480_000_000
    assert sum(row["capex"] for row in right.values()) == 480_000_000
    assert npv(report)["delta"] is None
    assert npv(report)["reasons"] == ["horizon_mismatch"]

    anchored = json.loads(SAMPLE.read_text())
    anchored["cases"]["ccgt"]["annual_receipts"]["streams"]["anchor"] = {
        "kind": "other",
        "source": "Declare the 2028 start on both sides",
        "cash": {"2028": 0},
    }
    base = save(tmp_path / "anchored.json", anchored)
    report = compare_measures(base, overrides=changes)
    assert annual(report, "alternative")[2028]["capex"] == 0
    assert npv(report)["delta"] == pytest.approx(36_740_740.74074074, abs=1e-6, rel=0)
    anchored["cases"]["ccgt"]["plant"]["capital_cost_gbp"] = {
        "2029": 200_000_000,
        "2030": 280_000_000,
    }
    standalone = save(tmp_path / "shifted.json", anchored)
    complete = compare_measures(base, compare=standalone)
    assert complete["measures"] == report["measures"]
    assert (
        complete["alternative"]["annual_cashflows"]
        == report["alternative"]["annual_cashflows"]
    )


@pytest.mark.parametrize(
    ("sections", "error"),
    [
        (
            {
                "scenario": {
                    "fuel_price_gbp_per_mwh": {str(y): 25 for y in range(2030, 2053)}
                }
            },
            r"missing years: 2053, 2054.*fuel_price_gbp_per_mwh",
        ),
        (
            {"scenario": {"load_factor": {"2030": 1}}},
            r"missing years: 2031.*load_factor",
        ),
        (
            {"plant": {"availability": {"2030": 1}}},
            r"missing years: 2031.*availability",
        ),
        ({"scenario": {"unknown_price": 10}}, "unknown_price"),
        ({"plant": {"efficiency": {"2030": 0.55}}}, "Efficiency.*finite"),
        (
            {"scenario": {"fuel_price_gbp_per_mwh": None}},
            "fuel_price_gbp_per_mwh.*null",
        ),
        (
            {
                "annual_receipts": {
                    "streams": {"market": {"achieved_price_per_mwh": {"2030": 1}}}
                }
            },
            "achieved_price_per_mwh.*missing:.*2031",
        ),
        (
            {
                "annual_receipts": {
                    "streams": {"capacity-contract": {"price_per_kw_year": {"2030": 1}}}
                }
            },
            "price_per_kw_year missing years:.*2031",
        ),
        (
            {"annual_receipts": {"streams": {"nonexistent": {"cash": {}}}}},
            "Unknown receipt stream",
        ),
        (
            {"scenario": {"load_factor": {"2030": 0, "02030": 1}}},
            "more than one value for 2030",
        ),
    ],
)
def test_invalid_overrides_use_domain_validation(tmp_path, sections, error):
    with pytest.raises((TypeError, ValueError), match=error):
        compare_measures(SAMPLE, overrides=override(tmp_path, sections))


def test_zero_scalar_and_sparse_lifecycle_replacement(tmp_path):
    patch = override(
        tmp_path,
        {
            "scenario": {"fuel_price_gbp_per_mwh": 0},
            "plant": {"major_maintenance_gbp": {}},
        },
    )
    report = compare_measures(SAMPLE, overrides=patch)
    assert annual(report, "alternative")[2042]["major_maintenance"] == 0
    assert annual(report, "alternative")[2028]["capex"] == 200_000_000
    assert npv(report)["delta"] == pytest.approx(
        24 * 64_981_671.38778207 + 25_000_000 / 1.08**13, abs=2e-6, rel=0
    )


@pytest.mark.parametrize("source", ["case_file", "named", "manifest"])
def test_csv_paths_are_relative_to_declarations(tmp_path, source):
    raw = json.loads(SAMPLE.read_text())
    case = raw["cases"]["ccgt"]
    del case["scenario"]["fuel_price_gbp_per_mwh"]
    base = tmp_path / "base" / "source.json"
    change = tmp_path / "overlay" / "edit.json"
    if source == "case_file":
        plant_file = save(
            tmp_path / "plant" / "ccgt.json",
            {
                "plant": case.pop("plant"),
                "scenario": {**case.pop("scenario"), "market_data_csv": "fuel.csv"},
                "financial": raw.pop("financial"),
            },
        )
        case["case_file"] = "../plant/ccgt.json"
        base_csv = plant_file.with_name("fuel.csv")
        patch = {"cases": {"ccgt": {"scenario": {"market_data_csv": "fuel.csv"}}}}
    elif source == "named":
        raw["markets"] = {"gas": "fuel.csv"}
        case["market"] = "gas"
        base_csv = base.with_name("fuel.csv")
        patch = {"markets": {"gas": "fuel.csv"}}
    else:
        case["scenario"]["market_data_csv"] = "fuel.csv"
        base_csv = base.with_name("fuel.csv")
        patch = {"cases": {"ccgt": {"scenario": {"market_data_csv": "fuel.csv"}}}}
    save(base, raw)
    save(change, patch)
    alt_csv = change.with_name("fuel.csv")
    header = "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n"

    def write_prices(path, price, end):
        path.write_text(
            header + "".join(f"{y},real,2026,{price}\n" for y in range(2030, end)),
            encoding="utf-8",
        )

    write_prices(base_csv, 24, 2055)
    write_prices(alt_csv, 25, 2055)
    report = compare_measures(base, overrides=change)
    assert npv(report)["delta"] == pytest.approx(-64_981_671.38778207, abs=1e-6, rel=0)
    assert (
        report["base"]["sources"]["market_profile"]["prices"]["fuel_price_gbp_per_mwh"][
            "2030"
        ]
        == 24
    )
    assert Path(report["alternative"]["sources"]["market_profile"]["source"]) == alt_csv
    if source == "case_file":
        another_edit = override(tmp_path, {"plant": {"capital_cost_gbp": {"2029": 2}}})
        kept = compare_measures(base, overrides=another_edit)
        assert npv(kept)["reasons"] == ["horizon_mismatch"]
        assert annual(kept, "alternative")[2029]["capex"] == 2
        assert (
            Path(kept["alternative"]["sources"]["market_profile"]["source"]).resolve()
            == base_csv
        )
    write_prices(alt_csv, 25, 2053)
    with pytest.raises(
        ValueError, match=r"2053 for fuel_price_gbp_per_mwh.*Missing years: 2053, 2054"
    ):
        compare_measures(base, overrides=change)
    alt_csv.write_text(
        header.replace("fuel_price_gbp_per_mwh", "co2_transport_storage_gbp_per_tonne")
        + "".join(f"{y},real,2026,25\n" for y in range(2030, 2055)),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="Replacement market CSV omits.*fuel_price_gbp_per_mwh"
    ):
        compare_measures(base, overrides=change)


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"currency": "EUR"}, "reporting_currency_mismatch"),
        ({"base_year": 2031}, "valuation_date_mismatch"),
        ({"discount_rate": 0.09}, "discount_rate_mismatch"),
        ({"capex": {"2029": 20}}, "horizon_mismatch"),
        ({"cash_flow_basis": "real", "discount_rate_basis": "real"}, "unknown_basis"),
    ],
)
def test_incomparable_values_are_still_reported(tmp_path, changed, reason):
    project = {
        "currency": "GBP",
        "base_year": 2030,
        "discount_rate": 0.08,
        "cash_flow_basis": "nominal",
        "discount_rate_basis": "nominal",
        "capex": {"2030": 100},
        "revenue": {"2031": 120},
    }
    base = save(tmp_path / "base.json", {"cases": {"ccgt": {"dcf": project}}})
    report = compare_measures(base, overrides=override(tmp_path, {"dcf": changed}))
    assert npv(report)["base"] is not None
    assert npv(report)["alternative"] is not None
    assert npv(report)["delta"] is None
    assert reason in npv(report)["reasons"]


def test_duplicate_members_and_mode_controls(tmp_path):
    change = tmp_path / "duplicate.json"
    change.write_text('{"cases":{"ccgt":{},"ccgt":{}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Repeated JSON key.*ccgt"):
        compare_measures(SAMPLE, overrides=change)
    with pytest.raises(ValueError, match="exactly one"):
        compare_measures(SAMPLE, overrides=change, compare=SAMPLE)
    with pytest.raises(ValueError, match="Choose distinct measures"):
        compare_measures(
            SAMPLE, overrides=change, measures=["project-npv", "project-npv"]
        )
    with pytest.raises(ValueError, match="unexpected case IDs"):
        compare_measures(SAMPLE, overrides=save(change, {"cases": {"elsewhere": {}}}))
    result = CliRunner().invoke(
        main,
        ["portfolio", str(SAMPLE), "--overrides", str(change), "--term-years", "15"],
    )
    assert result.exit_code != 0
    assert "Capacity options require" in result.output


def test_incomplete_profile_cannot_refill_from_base(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    raw["cases"]["ccgt"]["scenario"]["fuel_price_gbp_per_mwh"] = {
        str(year): 24 for year in range(2030, 2055)
    }
    base = save(tmp_path / "base.json", raw)
    patch = override(tmp_path, {"scenario": {"fuel_price_gbp_per_mwh": {"2030": 25}}})
    with pytest.raises(
        ValueError, match=r"missing years: 2031.*2054.*fuel_price_gbp_per_mwh"
    ):
        compare_measures(base, overrides=patch)


def test_case_selection_and_receipt_scope_guard(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    raw["cases"]["second"] = raw["cases"]["ccgt"]
    base = save(tmp_path / "base.json", raw)
    with pytest.raises(ValueError, match="Select a portfolio case explicitly"):
        compare_measures(base, overrides=OVERRIDES / "fuel.json")
    assert (
        compare_measures(base, overrides=OVERRIDES / "fuel.json", case="ccgt")["case"]
        == "ccgt"
    )
    with pytest.raises(ValueError, match="unexpected case IDs: ccgt"):
        compare_measures(base, overrides=OVERRIDES / "fuel.json", case="second")
    del raw["cases"]["second"]
    del raw["cases"]["ccgt"]["annual_receipts"]["streams"]["capacity-contract"]
    alternative = save(tmp_path / "other.json", raw)
    with pytest.raises(ValueError, match="Unknown portfolio case 'second'"):
        compare_measures(base, compare=alternative, case="second")
    assert npv(compare_measures(base, compare=alternative, case="ccgt"))["reasons"] == [
        "receipt_scope_mismatch"
    ]


def test_shared_financial_cannot_be_shadowed_by_another_override(tmp_path):
    patch = save(
        tmp_path / "shadowed.json",
        {
            "financial": {"discount_rate": "INVALID"},
            "cases": {
                "ccgt": {
                    "financial": {"discount_rate": 0.1, "discount_rate_basis": "real"}
                }
            },
        },
    )
    with pytest.raises(
        ValueError, match="shadowed shared financial fields.*discount_rate"
    ):
        compare_measures(SAMPLE, overrides=patch)


def test_unused_overrides_are_rejected(tmp_path):
    project = {
        "currency": "GBP",
        "base_year": 2030,
        "discount_rate": 0.08,
        "cash_flow_basis": "nominal",
        "discount_rate_basis": "nominal",
        "capex": {"2030": 100},
        "revenue": {"2031": 120},
    }
    base = save(tmp_path / "dcf.json", {"cases": {"ccgt": {"dcf": project}}})
    patch = save(tmp_path / "shared.json", {"financial": {"unknown": 1}})
    with pytest.raises(ValueError, match="Shared financial overrides require a plant"):
        compare_measures(base, overrides=patch)
    sample = json.loads(SAMPLE.read_text())
    raw = sample["cases"]["ccgt"]
    plant_base = save(
        tmp_path / "independent.json",
        {
            "financial": sample["financial"],
            "cases": {
                "ccgt": {
                    "plant": raw["plant"],
                    "scenario": raw["scenario"],
                    "dcf": project,
                }
            },
        },
    )
    with pytest.raises(
        ValueError,
        match="Plant, operating, financial and market overrides require shared",
    ):
        compare_measures(plant_base, overrides=OVERRIDES / "fuel.json")
    invalid_financial = save(
        tmp_path / "invalid-financial.json", {"financial": {"discount_rate": "INVALID"}}
    )
    with pytest.raises(
        ValueError, match="financial and market overrides require shared"
    ):
        compare_measures(plant_base, overrides=invalid_financial)


MEASURES = ("lcoe", "project-npv", "capacity-break-even")
CAPACITY = {"target": "capacity-contract", "start_year": 2030, "term_years": 15}


def test_three_measure_refresh_and_installed_cli_shape(tmp_path):
    patch = OVERRIDES / "fuel.json"
    report = compare_measures(SAMPLE, overrides=patch, measures=MEASURES, **CAPACITY)
    results = report["measures"]
    assert results["lcoe"]["base"] == pytest.approx(86.2761394522715, abs=1e-12, rel=0)
    assert results["lcoe"]["delta"] == pytest.approx(1.81818181818182, abs=1e-12, rel=0)
    assert results["capacity-break-even"]["base"] == pytest.approx(
        2.279694049403, abs=1e-12, rel=0
    )
    assert results["capacity-break-even"]["delta"] == pytest.approx(
        12.0504430117723, abs=1e-12, rel=0
    )
    assert abs(report["alternative"]["quote"]["repriced_npv"]) < 1e-6
    base_quote = calculate_measure(SAMPLE, measure="capacity-break-even", **CAPACITY)
    assert report["base"]["quote"] == base_quote.to_dict()["quote"]
    base_manifest = json.loads(SAMPLE.read_text())
    base_manifest["cases"]["ccgt"]["scenario"].update(
        json.loads(patch.read_text())["cases"]["ccgt"]["scenario"]
    )
    complete_manifest = save(tmp_path / "complete.json", base_manifest)
    complete_result = compare_measures(
        SAMPLE, compare=complete_manifest, measures=MEASURES, **CAPACITY
    )
    assert complete_result["measures"] == results
    for key in ("lcoe", "annual_cashflows", "quote", "receipts"):
        assert complete_result["alternative"][key] == report["alternative"][key]

    args = ["portfolio", str(SAMPLE), "--overrides", str(patch), "--json"]
    for measure in MEASURES:
        args.extend(("--measure", measure))
    args.extend(
        ("--target", "capacity-contract", "--start-year", "2030", "--term-years", "15")
    )
    cli = CliRunner().invoke(main, args)
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.output) == report


def test_all_cash_horizons_must_match_for_capex_shift(tmp_path):
    patch = OVERRIDES / "capex.json"
    result = compare_measures(
        SAMPLE, overrides=patch, measures=MEASURES, quote_basis="indexed", **CAPACITY
    )
    for measure in MEASURES:
        decision = result["measures"][measure]
        assert decision["base"] is not None and decision["alternative"] is not None
        assert decision["reasons"] == ["horizon_mismatch"]
        assert decision["delta"] is None
    raw = json.loads(SAMPLE.read_text())
    raw["cases"]["ccgt"]["shared_annual_costs"]["development_cost_gbp"] = {"2028": 0}
    anchored = save(tmp_path / "anchored.json", raw)
    result = compare_measures(
        anchored, overrides=patch, measures=MEASURES, quote_basis="indexed", **CAPACITY
    )
    assert result["measures"]["lcoe"]["delta"] == pytest.approx(
        -1.02800290258319, abs=1e-12, rel=0
    )
    assert result["measures"]["capacity-break-even"]["delta"] == pytest.approx(
        -6.45236473153583, abs=1e-12, rel=0
    )
    assert npv(result)["delta"] == pytest.approx(36_740_740.74074074, abs=1e-6, rel=0)


def capacity_edit(tmp_path, fields):
    return override(
        tmp_path,
        {"annual_receipts": {"streams": {"capacity-contract": fields}}},
    )


def test_indexed_quote_preserves_same_stream_outside_window(tmp_path):
    rates = {str(year): 25 for year in range(2030, 2055)}
    rates["2045"] = 26
    patch = capacity_edit(tmp_path, {"price_per_kw_year": rates})
    result = compare_measures(
        SAMPLE, overrides=patch, measures=MEASURES, quote_basis="indexed", **CAPACITY
    )
    assert result["measures"]["capacity-break-even"]["delta"] == pytest.approx(
        -0.0322947154533673, abs=1e-12, rel=0
    )
    assert result["measures"]["lcoe"]["delta"] == 0
    rates["2044"], rates["2045"] = 26, 25
    patch = capacity_edit(tmp_path, {"price_per_kw_year": rates})
    result = compare_measures(
        SAMPLE, overrides=patch, measures=MEASURES, quote_basis="indexed", **CAPACITY
    )
    assert result["measures"]["capacity-break-even"]["delta"] == 0
    assert npv(result)["delta"] > 0


def test_quote_guards_paid_fractions_and_index_reference(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    stream = raw["cases"]["ccgt"]["annual_receipts"]["streams"]["capacity-contract"]
    term = {**stream["paid_year_fraction"], "2030": 0.5}
    indexed = {**stream["indexation"], "reference_year": 2029}
    patch = capacity_edit(tmp_path, {"paid_year_fraction": term, "indexation": indexed})
    result = compare_measures(
        SAMPLE, overrides=patch, measures=MEASURES, quote_basis="indexed", **CAPACITY
    )
    quote = result["measures"]["capacity-break-even"]
    assert quote["reasons"] == ["capacity_term_mismatch", "capacity_index_mismatch"]
    assert quote["base"] is not None and quote["alternative"] is not None
    assert quote["delta"] is None
    assert result["alternative"]["quote"]["billed_kw"]["2030"] == 315_000
    assert npv(result)["comparable"]


def test_quote_basis_and_hurdle_guards_are_independent(tmp_path):
    patch = save(tmp_path / "hurdle.json", {"financial": {"discount_rate": 0.09}})
    report = compare_measures(SAMPLE, overrides=patch, measures=MEASURES, **CAPACITY)
    assert report["measures"]["lcoe"]["warnings"] == ["discount_rate_difference"]
    for result in report["measures"].values():
        assert result["reasons"] == ["discount_rate_mismatch"]
        assert result["delta"] is None

    raw = json.loads(SAMPLE.read_text())
    raw["financial"]["price_base_year"] = 2025
    raw["financial"]["reporting_price_base_year"] = 2025
    case = raw["cases"]["ccgt"]
    case["shared_annual_costs"]["dcf_real_price_base_year"] = 2025
    case["annual_receipts"]["price_base_year"] = 2025
    other = save(tmp_path / "price-year.json", raw)
    report = compare_measures(SAMPLE, compare=other, measures=MEASURES, **CAPACITY)
    for result in report["measures"].values():
        assert result["reasons"] == ["reporting_period_mismatch"]
        assert result["delta"] is None


def test_quote_when_only_the_retained_forecast_is_missing(tmp_path):
    rates = {str(year): 25 for year in range(2030, 2055) if year != 2045}
    patch = capacity_edit(tmp_path, {"price_per_kw_year": rates})
    report = compare_measures(SAMPLE, overrides=patch, measures=MEASURES, **CAPACITY)
    quote = report["measures"]["capacity-break-even"]
    assert quote["base"] is not None
    assert quote["alternative"] is None
    assert "alternative:capacity_retained_forecast_missing" in quote["reasons"]
    assert "alternative:project_forecast_missing" in npv(report)["reasons"]
    assert report["measures"]["lcoe"]["comparable"]

    rates["2045"] = rates.pop("2030")
    patch = capacity_edit(tmp_path, {"price_per_kw_year": rates})
    report = compare_measures(SAMPLE, overrides=patch, measures=MEASURES, **CAPACITY)
    assert report["measures"]["capacity-break-even"]["delta"] == 0
    assert npv(report)["delta"] is None


def test_selected_capacity_term_can_be_unavailable_on_one_side(tmp_path):
    fractions = {str(year): 1 for year in range(2031, 2055)}
    raw = json.loads(SAMPLE.read_text())
    stream = raw["cases"]["ccgt"]["annual_receipts"]["streams"]["capacity-contract"]
    indexation = {
        **stream["indexation"],
        "multipliers": {
            key: stream["indexation"]["multipliers"][key] for key in fractions
        },
    }
    patch = capacity_edit(
        tmp_path, {"paid_year_fraction": fractions, "indexation": indexation}
    )
    report = compare_measures(SAMPLE, overrides=patch, measures=MEASURES, **CAPACITY)
    quote = report["measures"]["capacity-break-even"]
    assert quote["base"] is not None and quote["alternative"] is None
    assert "alternative:capacity_term_unavailable" in quote["reasons"]
    assert npv(report)["alternative"] is not None


def test_lcoe_only_supports_cases_without_a_dcf(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    case = raw["cases"]["ccgt"]
    for key in ("dcf", "shared_annual_costs", "annual_receipts"):
        del case[key]
    only_lcoe = save(tmp_path / "only-lcoe.json", raw)
    patch = OVERRIDES / "fuel.json"
    with pytest.raises(ValueError, match="require shared annual costs"):
        compare_measures(only_lcoe, overrides=patch, measures=("lcoe", "project-npv"))
    report = compare_measures(only_lcoe, overrides=patch, measures=("lcoe",))
    assert report["measures"]["lcoe"]["delta"] == pytest.approx(
        1.81818181818182, abs=1e-12
    )
    report = compare_measures(SAMPLE, compare=only_lcoe, measures=MEASURES, **CAPACITY)
    assert report["measures"]["lcoe"]["alternative"] is not None
    assert "alternative:project_not_applicable" in npv(report)["reasons"]
    assert (
        "alternative:capacity_project_unavailable"
        in report["measures"]["capacity-break-even"]["reasons"]
    )


def test_complete_manifest_reports_declared_fields_and_presence(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    raw["cases"]["ccgt"]["plant"]["capital_cost_gbp"] = {
        "2029": 200_000_000,
        "2030": 280_000_000,
    }
    raw["cases"]["ccgt"]["scenario"]["load_factor"] = 0
    del raw["cases"]["ccgt"]["scenario"]["hours_in_year"]
    alternative = save(tmp_path / "alternative.json", raw)
    report = compare_measures(SAMPLE, compare=alternative)
    changes = {tuple(row["field_path"]): row for row in report["assumptions_changed"]}
    capex = changes["member", "plant", "capital_cost_gbp"]
    assert capex["base"] == {"2028": 200_000_000, "2029": 280_000_000}
    assert capex["alternative"] == {"2029": 200_000_000, "2030": 280_000_000}
    assert capex["base_source"] == str(SAMPLE)
    assert capex["alternative_source"] == str(alternative)
    assert changes["member", "scenario", "load_factor"]["alternative"] == 0
    omitted = changes["member", "scenario", "hours_in_year"]
    assert omitted["base_declared"] and not omitted["alternative_declared"]
    assert omitted["base"] == 8760 and omitted["alternative"] is None
    assert len(changes) == 3
    assert compare_measures(SAMPLE, compare=SAMPLE)["assumptions_changed"] == []


def test_complete_manifest_diff_traces_unchanged_csv_reference_to_new_file(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    del raw["cases"]["ccgt"]["scenario"]["fuel_price_gbp_per_mwh"]
    raw["markets"] = {"fuel": "forecast.csv"}
    raw["cases"]["ccgt"]["market"] = "fuel"
    base = save(tmp_path / "base" / "plant.json", raw)
    other = save(tmp_path / "other" / "plant.json", raw)
    header = "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n"
    for path, amount in ((base, 24), (other, 25)):
        path.with_name("forecast.csv").write_text(
            header + "".join(f"{y},real,2026,{amount}\n" for y in range(2030, 2055)),
            encoding="utf-8",
        )
    result = compare_measures(base, compare=other)
    changes = {tuple(row["field_path"]): row for row in result["assumptions_changed"]}
    declared = changes["markets", "fuel"]
    assert declared["base"] == declared["alternative"] == "forecast.csv"
    assert declared["base_reference"] == str(base.with_name("forecast.csv"))
    assert declared["alternative_reference"] == str(other.with_name("forecast.csv"))
    effective = changes["effective_market", "fuel_price_gbp_per_mwh"]
    assert effective["base"]["prices"]["2030"] == 24
    assert effective["alternative"]["prices"]["2030"] == 25


def test_complete_manifest_diff_retains_empty_shared_cost_declaration(tmp_path):
    raw = json.loads(SAMPLE.read_text())
    raw["financial"].update(
        price_basis="nominal", discount_rate_basis="nominal", inflation_rate=0.03
    )
    case = raw["cases"]["ccgt"]
    del case["annual_receipts"]
    case["shared_annual_costs"] = {}
    case["dcf"].update(cash_flow_basis="nominal", revenue={"2030": 1_000_000})
    base = save(tmp_path / "base.json", raw)
    del case["shared_annual_costs"]
    alternative = save(tmp_path / "alternative.json", raw)

    report = compare_measures(base, compare=alternative)
    (change,) = report["assumptions_changed"]
    assert change["field_path"] == ["member", "shared_annual_costs"]
    assert change["base_declared"] and change["base"] == {}
    assert not change["alternative_declared"]
    assert "cost_model_mismatch" in npv(report)["reasons"]

    case["shared_annual_costs"] = {"development_cost_gbp": {"2029": 25_000_000}}
    expanded = save(tmp_path / "expanded.json", raw)
    expanded_changes = compare_measures(base, compare=expanded)["assumptions_changed"]
    assert [x["field_path"] for x in expanded_changes] == [
        ["member", "shared_annual_costs", "development_cost_gbp"]
    ]

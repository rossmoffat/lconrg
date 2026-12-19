"""Opt-in DCF batch parity, replay and safe publication."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import DCFProject, calculate_dcf, calculate_portfolio, load_portfolio
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/portfolio/project-dcf.json"


def test_python_dcf_batch_matches_individual_projects():
    expected = {
        "gb-wind": DCFProject(
            currency="GBP",
            base_year=2030,
            discount_rate=0.1,
            capex={2030: 100},
            revenue={2031: 66, 2032: 60.5},
        ),
        "ie-wind": DCFProject(
            currency="EUR",
            base_year=2030,
            discount_rate=0,
            capex={2030: 80},
            operating_costs={2031: 15},
            revenue={2031: 100},
        ),
    }
    entries = load_portfolio(SAMPLE)
    assert list(entries) == list(expected)
    assert entries["gb-wind"].financial_sources["discount_rate"] == "shared"
    assert entries["ie-wind"].financial_sources["discount_rate"] == "case"
    batch = calculate_portfolio(entries, include_dcf=True)
    via_path = calculate_portfolio(SAMPLE, include_dcf=True)
    legacy = calculate_portfolio(entries)
    for name, project in expected.items():
        assert entries[name].dcf_project == project
        individual = calculate_dcf(project)
        assert legacy[name].dcf is None
        for run in (batch, via_path):
            member = run[name]
            assert member.hurdle_source == legacy[name].hurdle_source
            assert (
                member.result.lcoe_gbp_per_mwh == legacy[name].result.lcoe_gbp_per_mwh
            )
            assert member.dcf.currency == individual.currency
            assert member.dcf.npv == individual.npv
            pd.testing.assert_frame_equal(
                member.dcf.annual_cashflows,
                individual.annual_cashflows,
                check_exact=True,
            )
    assert batch["gb-wind"].dcf.annual_cashflows.discounted_net_cash.to_list() == (
        pytest.approx([-100, 60, 50], rel=0, abs=1e-12)
    )
    assert batch["ie-wind"].dcf.annual_cashflows.discounted_net_cash.to_list() == (
        pytest.approx([-80, 85], rel=0, abs=1e-12)
    )
    assert batch["gb-wind"].dcf.npv == pytest.approx(10, rel=0, abs=1e-12)
    assert batch["ie-wind"].dcf.npv == 5


def test_cli_dcf_summary_csv_and_replay(tmp_path):
    runner = CliRunner()
    legacy = runner.invoke(main, ["portfolio", str(SAMPLE), "--json"])
    assert legacy.exit_code == 0, legacy.output
    dcf_csv = tmp_path / "dcf.csv"
    lcoe_csv = tmp_path / "lcoe.csv"
    snapshot = tmp_path / "replay.json"
    args = ["portfolio", str(SAMPLE), "--json"]
    output = runner.invoke(
        main,
        args
        + [
            "--dcf-csv",
            str(dcf_csv),
            "--csv",
            str(lcoe_csv),
            "--replay-manifest",
            str(snapshot),
        ],
    )
    assert output.exit_code == 0, output.output
    report = json.loads(output.stdout)
    rows = pd.read_csv(dcf_csv)
    assert rows["case"].drop_duplicates().tolist() == ["gb-wind", "ie-wind"]
    assert pd.read_csv(lcoe_csv)["case"].drop_duplicates().tolist() == list(report)
    for name, entry in load_portfolio(SAMPLE).items():
        expected = calculate_dcf(entry.dcf_project)
        assert report[name].pop("dcf") == {
            "currency": expected.currency,
            "base_year": entry.dcf_project.base_year,
            "discount_rate": entry.dcf_project.discount_rate,
            "npv": expected.npv,
        }
        subset = rows[rows["case"] == name].drop(columns="case").set_index("year")
        assert subset.pop("currency").tolist() == [expected.currency] * len(subset)
        pd.testing.assert_frame_equal(
            subset,
            expected.annual_cashflows,
            check_exact=False,
            check_dtype=False,
            rtol=0,
            atol=1e-12,
        )
    assert report == json.loads(legacy.stdout)
    resolved = json.loads(snapshot.read_text())["resolved"]
    assert "dcf_discount_rate_source" not in resolved["gb-wind"]
    assert "cash_flow_basis" not in resolved["gb-wind"]["dcf_project"]
    assert "discount_rate_basis" not in resolved["gb-wind"]["dcf_project"]
    assert runner.invoke(main, args + ["--dcf"]).stdout == output.stdout
    replay_csv = tmp_path / "replayed.csv"
    replayed = runner.invoke(
        main, ["replay", str(snapshot), "--json", "--dcf-csv", str(replay_csv)]
    )
    assert replayed.exit_code == 0, replayed.output
    assert replayed.stdout == output.stdout
    assert replay_csv.read_bytes() == dcf_csv.read_bytes()


def test_mixed_batch_and_override(tmp_path):
    data = json.loads(SAMPLE.read_text())
    data["cases"]["gb-wind"]["dcf"]["discount_rate"] = 0
    del data["cases"]["ie-wind"]["dcf"]
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(data))
    members = calculate_portfolio(path, include_dcf=True)
    assert members["gb-wind"].finance.rate == 0.1
    assert members["gb-wind"].dcf.npv == 26.5
    assert members["ie-wind"].dcf is None


@pytest.fixture
def basis_manifest(tmp_path):
    data = json.loads(SAMPLE.read_text())
    data["financial"].update(discount_rate=0.05, discount_rate_basis="real")
    member = data["cases"]["gb-wind"]
    member["dcf"].update(cash_flow_basis="real", revenue={"2031": 115})
    data["cases"] = {"gb-wind": member}
    path = tmp_path / "basis.json"
    return data, path


def test_basis_checked_projects_and_replay(basis_manifest):
    data, path = basis_manifest
    member = data["cases"]["gb-wind"]
    data["cases"]["nominal"] = {
        **member,
        "dcf": {
            **member["dcf"],
            "revenue": {"2031": 118.45},
            "cash_flow_basis": "nominal",
            "discount_rate": 0.0815,
            "discount_rate_basis": "nominal",
        },
    }
    path.write_text(json.dumps(data))
    results = calculate_portfolio(path, include_dcf=True)
    runner = CliRunner()
    snapshot = path.with_name("replay.json")
    args = ["portfolio", str(path), "--dcf"]
    output = runner.invoke(main, args + ["--json", "--replay-manifest", str(snapshot)])
    assert output.exit_code == 0, output.output
    report = json.loads(output.stdout)
    # 3% inflation scales both the receipt (115 * 1.03) and the gross
    # nominal hurdle (1.05 * 1.03). The year-zero outlay is unchanged.
    expected = -100 + 115 / 1.05
    for label, rate, basis, source in (
        ("gb-wind", 0.05, "real", "shared"),
        ("nominal", 0.0815, "nominal", "dcf"),
    ):
        member = results[label]
        assert member.dcf_discount_rate_source == source
        assert member.dcf.npv == pytest.approx(expected, rel=0, abs=1e-12)
        assert report[label]["dcf"] == {
            "base_year": 2030,
            "currency": "GBP",
            "npv": member.dcf.npv,
            "discount_rate": rate,
            "cash_flow_basis": basis,
            "discount_rate_basis": basis,
            "discount_rate_source": source,
        }
    assert "0.05 real discount rate (shared)" in runner.invoke(main, args).output
    assert "0.0815 nominal discount rate (dcf)" in runner.invoke(main, args).output
    path.unlink()
    replayed = runner.invoke(main, ["replay", str(snapshot), "--json"])
    assert replayed.exit_code == 0, replayed.output
    assert replayed.stdout == output.stdout


def test_text_preserves_effective_discount_rate_near_minus_one(basis_manifest):
    data, path = basis_manifest
    data["cases"]["gb-wind"]["dcf"].update(
        discount_rate=-0.99999997, discount_rate_basis="real"
    )
    path.write_text(json.dumps(data))
    result = CliRunner().invoke(main, ["portfolio", str(path), "--dcf"])
    assert result.exit_code == 0, result.output
    assert "-0.99999997 real discount rate" in result.output


@pytest.mark.parametrize(
    ("cash_basis", "rate_basis", "override"),
    [
        ("nominal", "real", False),
        ("real", "nominal", False),
        ("nominal", "real", True),
        ("real", "nominal", True),
    ],
)
def test_portfolio_basis_mismatches_fail(
    basis_manifest, cash_basis, rate_basis, override
):
    data, path = basis_manifest
    project = data["cases"]["gb-wind"]["dcf"]
    project["cash_flow_basis"] = cash_basis
    hurdle = project if override else data["financial"]
    hurdle.update(discount_rate=0.05, discount_rate_basis=rate_basis)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="cash-flow basis.*does not match"):
        calculate_portfolio(path, include_dcf=True)


@pytest.mark.parametrize(
    ("dcf_changes", "financial_changes", "message"),
    [
        ({"cash_flow_basis": None}, {}, "cash_flow_basis must be"),
        ({"cash_flow_basis": "unknown"}, {}, "cash_flow_basis must be"),
        ({"discount_rate": 0}, {}, "override requires discount_rate_basis"),
        ({"discount_rate_basis": "real"}, {}, "Supply dcf.discount_rate with"),
        ({}, {"discount_rate": 0}, "from the same financial layer"),
        ({}, {"discount_rate_basis": "real"}, "from the same financial layer"),
    ],
)
def test_incomplete_or_split_discount_basis(
    basis_manifest, dcf_changes, financial_changes, message
):
    data, path = basis_manifest
    member = data["cases"]["gb-wind"]
    member["dcf"].update(dcf_changes)
    member["financial"] = financial_changes
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_portfolio(path)


def test_inherited_hurdle_requires_a_declared_basis(basis_manifest):
    data, path = basis_manifest
    data["cases"]["gb-wind"]["dcf"]["cash_flow_basis"] = "nominal"
    del data["financial"]["discount_rate_basis"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="from the same financial layer"):
        load_portfolio(path)


def test_effective_plant_and_python_hurdle_sources(basis_manifest):
    data, path = basis_manifest
    case = data["cases"]["gb-wind"]
    case["plant"].update(discount_rate=0.1, discount_rate_basis="real")
    path.write_text(json.dumps(data))
    entries = load_portfolio(path)
    run = calculate_portfolio(entries, include_dcf=True)["gb-wind"]
    assert run.dcf_discount_rate_source == "plant"
    assert run.dcf.npv == pytest.approx(-100 + 115 / 1.1, rel=0, abs=1e-12)
    entry = entries["gb-wind"]
    overridden = replace(entry, dcf_project=replace(entry.dcf_project, discount_rate=0))
    run = calculate_portfolio({"override": overridden}, include_dcf=True)["override"]
    assert run.dcf_discount_rate_source == "dcf"
    assert run.dcf.npv == 15
    case["financial"] = {"use_common_discount_rate": True}
    path.write_text(json.dumps(data))
    run = calculate_portfolio(path, include_dcf=True)["gb-wind"]
    assert run.dcf_discount_rate_source == "shared"
    assert run.dcf.npv == pytest.approx(-100 + 115 / 1.05, rel=0, abs=1e-12)


def test_standalone_basis_opt_in():
    project = DCFProject(
        currency="GBP",
        base_year=2030,
        discount_rate=0.05,
        capex={2030: 100},
        revenue={2031: 118.45},
    )
    # The unlabelled legacy calculation cannot identify the mismatch.
    assert calculate_dcf(project).npv == pytest.approx(-100 + 118.45 / 1.05)
    with pytest.raises(ValueError, match="discount_rate_basis must be"):
        calculate_dcf(replace(project, cash_flow_basis="nominal"))
    with pytest.raises(ValueError, match="cash-flow basis.*does not match"):
        calculate_dcf(
            replace(project, cash_flow_basis="nominal", discount_rate_basis="real")
        )
    checked = replace(
        project,
        cash_flow_basis="nominal",
        discount_rate_basis="nominal",
        discount_rate=0.0815,
    )
    assert calculate_dcf(checked).npv == pytest.approx(-100 + 115 / 1.05)


def test_invalid_dcf_does_not_publish_any_outputs(tmp_path):
    data = json.loads(SAMPLE.read_text())
    data["cases"]["ie-wind"]["dcf"]["capex"]["2030"] = -80
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Case 'ie-wind': Capex must be nonnegative"):
        calculate_portfolio(path, include_dcf=True)
    dcf_csv = tmp_path / "dcf.csv"
    lcoe_csv = tmp_path / "lcoe.csv"
    snapshot = tmp_path / "replay.json"
    result = CliRunner().invoke(
        main,
        [
            "portfolio",
            str(path),
            "--json",
            "--dcf-csv",
            str(dcf_csv),
            "--csv",
            str(lcoe_csv),
            "--replay-manifest",
            str(snapshot),
        ],
    )
    assert result.exit_code == 1
    assert not result.stdout
    assert "Case 'ie-wind': Capex must be nonnegative" in result.stderr
    assert set(tmp_path.iterdir()) == {path}


def test_dcf_exports_reject_aliases_and_existing_files(tmp_path):
    runner = CliRunner()
    target = tmp_path / "export.csv"
    args = ["portfolio", str(SAMPLE), "--dcf-csv", str(target)]
    for option in ("--csv", "--replay-manifest", "--inflation-audit-csv"):
        result = runner.invoke(main, args + [option, str(target)])
        assert result.exit_code == 1
        assert "Use distinct export paths" in result.output
        assert not target.exists()
    target.write_text("Keep this file")
    result = runner.invoke(main, args)
    assert result.exit_code == 1
    assert "Output already exists" in result.output
    assert target.read_text() == "Keep this file"

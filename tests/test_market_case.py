"""Exercise the file-backed public API and both CLI case arguments."""

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from lconrg import calculate_lcoe, load_case
from lconrg.cli import main


def write_case(directory, reference="prices.csv", start=2030, lifetime=2):
    data = {
        "plant": {
            "start_year": start,
            "lifetime_years": lifetime,
            "capacity_mw": 10,
            "efficiency": 0.5,
            "capital_cost_gbp": {"2028": 1000},
        },
        "scenario": {"market_data_csv": reference, "load_factor": 0.6},
        "financial": {
            "discount_rate": 0.05,
            "base_year": 2029,
            "price_base_year": 2025,
            "inflation_rate": 0.02,
        },
    }
    path = directory / "case.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, data


@pytest.mark.parametrize("basis,price_year", [("nominal", ""), ("real", "2025")])
def test_market_csv_matches_inline_case_and_cli(tmp_path, basis, price_year):
    case_path, data = write_case(tmp_path)
    forecast = tmp_path / "prices.csv"
    forecast.write_text(
        "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n"
        f"2032,{basis},{price_year},\n"
        f"2031,{basis},{price_year},0\n"
        f"2030,{basis},{price_year},-10\n",
        encoding="utf-8",
    )
    case = load_case(str(case_path))
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    data["scenario"].pop("market_data_csv")
    data["scenario"]["fuel_price_gbp_per_mwh"] = {"2030": -10, "2031": 0}
    data["financial"]["price_basis_overrides"] = {"fuel_price_gbp_per_mwh": basis}
    inline = tmp_path / "inline.json"
    inline.write_text(json.dumps(data), encoding="utf-8")
    ledger = tmp_path / "ledger.csv"
    cli = CliRunner().invoke(
        main,
        [
            "run",
            str(case_path),
            "--compare",
            str(inline),
            "--json",
            "--csv",
            str(ledger),
        ],
    )
    assert cli.exit_code == 0, cli.output
    summaries = json.loads(cli.stdout)
    source_bases = summaries["Base"].pop("market_price_bases")
    inline_bases = summaries["Comparison"].pop("market_price_bases")
    assert source_bases["fuel_price_gbp_per_mwh"]["source"] == "market_csv"
    assert inline_bases["fuel_price_gbp_per_mwh"]["source"] == "inline"
    assert summaries["Comparison"] == summaries["Base"]
    assert summaries["Base"]["lcoe_gbp_per_mwh"] == result.lcoe_gbp_per_mwh
    frames = pd.read_csv(ledger, index_col=["case", "year"])
    pd.testing.assert_frame_equal(frames.loc["Base"], frames.loc["Comparison"])


def test_comparison_resolves_each_case_relative_to_its_own_directory(tmp_path):
    case_paths = []
    for year in [2030, 2031]:
        folder = tmp_path / str(year)
        folder.mkdir()
        path, _ = write_case(folder, start=year, lifetime=1)
        (folder / "prices.csv").write_text(
            "year,price_basis,price_base_year,carbon_price_gbp_per_tonne\n"
            f"{year},real,2025,12\n",
            encoding="utf-8",
        )
        case_paths.append(str(path))
    cli = CliRunner().invoke(main, ["run", case_paths[0], "--compare", case_paths[1]])
    assert cli.exit_code == 0, cli.output
    assert "LCOE Scenario Lab" in cli.output


@pytest.mark.parametrize("reference", [0, None, "  ", {}, []])
def test_case_rejects_invalid_market_reference(tmp_path, reference):
    path, _ = write_case(tmp_path, reference)
    with pytest.raises(ValueError, match="case.json.*market_data_csv"):
        load_case(path)


def test_explicit_zero_price_conflicts_and_cli_keeps_stdout_clean(tmp_path):
    case, data = write_case(tmp_path, lifetime=1)
    (tmp_path / "prices.csv").write_text(
        "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n2030,real,2025,0\n",
        encoding="utf-8",
    )
    data["scenario"]["fuel_price_gbp_per_mwh"] = 0
    invalid = tmp_path / "duplicate.json"
    invalid.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError) as err:
        load_case(invalid)
    message = str(err.value)
    assert all(
        item in message for item in ("duplicate.json", "prices.csv", "fuel_price")
    )
    output = tmp_path / "export.csv"
    cli = CliRunner().invoke(
        main,
        ["run", str(case), "--compare", str(invalid), "--json", "--csv", str(output)],
    )
    assert cli.exit_code == 1
    assert cli.stdout == ""
    assert message in cli.stderr
    assert not output.exists()


def test_missing_market_file_identifies_case_and_forecast(tmp_path):
    case, _ = write_case(tmp_path)
    with pytest.raises(ValueError, match="case.json.*prices.csv"):
        load_case(case)

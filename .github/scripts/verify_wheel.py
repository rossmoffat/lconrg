"""Smoke-test the installed release wheel outside the source checkout."""

# ruff: noqa: S101

import csv
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from lconrg import (
    __version__,
    annualised_fixed_cost_breakdown,
    calculate_lcoe,
    compare_results,
    describe_finance,
    load_case,
)


def _cli(*args: str | Path) -> str:
    executable = Path(sys.executable).with_name("lconrg")
    return subprocess.check_output(  # noqa: S603
        [executable, *args], env={**os.environ, "COLUMNS": "160"}, text=True
    )


def _verify_desnz(root: Path) -> None:
    sample = root / "samples/desnz/2025/2030-portfolio/gas-ccgt__2030-central.json"
    case = load_case(sample)
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    reported = json.loads(_cli("run", sample, "--json"))["Base"]
    assert round(result.lcoe_gbp_per_mwh, 2) == 141.20
    assert reported["lcoe_gbp_per_mwh"] == result.lcoe_gbp_per_mwh


def _verify_dated_case(directory: Path) -> None:
    payload = {
        "plant": {
            "capacity_mw": 1,
            "efficiency": 1,
            "start_year": 2024,
            "lifetime_years": 1,
            "fixed_opex_gbp": 100,
            "price_base_date": "2023-12",
            "variable_opex_gbp_per_hour": 2,
        },
        "scenario": {"load_factor": 1, "hours_in_year": 366},
        "financial": {
            "base_year": 2023,
            "discount_rate": 0.08,
            "discount_rate_basis": "real",
            "dated": {
                "valuation_date": "2023-12-31",
                "reporting_price_date": "2023-12",
                "year_end": "03-31",
                "first_operating_date": "2024-01-01",
                "inflation_actuals": {
                    "source": "uk_cpi",
                    "vintage": "2024-02-14",
                    "months": {"2023-12": 100, "2024-01": 102},
                },
                "inflation_forecast": 1.01**12 - 1,
            },
        },
    }
    base_path = directory / "base.json"
    base_path.write_text(json.dumps(payload), encoding="utf-8")
    base = load_case(base_path)
    result = calculate_lcoe(base.plant, base.scenario, base.financial)
    assert describe_finance(base, result).reporting_period == "2023-12"
    fixed_cost = annualised_fixed_cost_breakdown(result)
    assert isclose(
        fixed_cost.fixed_opex_gbp_per_kw_year,
        result.annualised_fixed_cost_gbp_per_kw_year,
    )

    audit = directory / "audit.csv"
    report = json.loads(
        _cli("run", base_path, "--json", "--inflation-audit-csv", audit)
    )
    tariffs = report["Base"]["tariffs"]
    assert isclose(tariffs["inflation_linked_gbp_per_mwh"], 100 / 366 + 2)
    assert isclose(tariffs["flat_nominal_gbp_per_mwh"], (100 / 366 + 2) * 1.040502)
    with audit.open(newline="", encoding="utf-8") as audit_file:
        [row] = csv.DictReader(audit_file)
    assert row["payment_date"] == "2024-03-31"
    assert row["base_cpi_source"] == "actual"
    assert row["payment_cpi_source"] == "forecast"
    assert isclose(float(row["applied_multiplier"]), 1.040502)

    payload["plant"]["variable_opex_gbp_per_mwh"] = payload["plant"].pop(
        "variable_opex_gbp_per_hour"
    )
    canonical = directory / "canonical.json"
    canonical.write_text(json.dumps(payload), encoding="utf-8")
    assert json.loads(_cli("run", canonical, "--json")) == report

    payload["financial"]["dated"]["valuation_date"] = "2023-12-30"
    other_path = directory / "comparison.json"
    other_path.write_text(json.dumps(payload), encoding="utf-8")
    other = load_case(other_path)
    other_result = calculate_lcoe(other.plant, other.scenario, other.financial)
    decision = compare_results(base, result, other, other_result)
    assert not decision.comparable
    assert "valuation_date_mismatch" in decision.reasons
    comparison = _cli("run", base_path, "--compare", other_path)
    assert "Change not shown:" in comparison
    [header] = [line for line in comparison.splitlines() if "Component" in line]
    assert "Change" not in header


def _main() -> None:
    checkout, expected_version = sys.argv[1:]
    root = Path(checkout).resolve()
    assert not Path.cwd().resolve().is_relative_to(root)
    assert __version__ == expected_version
    assert expected_version in _cli("--version")
    for module in ("lconrg.lconrg", "lconrg_app", "streamlit"):
        assert find_spec(module) is None, (
            f"Unexpected module in wheel environment: {module}"
        )
    _verify_desnz(root)
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        _verify_dated_case(Path(directory))


if __name__ == "__main__":
    _main()

"""Collect the v2026.12.19 outputs through the public Python and CLI interfaces."""

import json
import sys
from dataclasses import asdict
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from click.testing import CliRunner

import lconrg
from lconrg import calculate_lcoe, calculate_portfolio, load_case
from lconrg.cli import main

DESNZ = Path("samples/desnz")
GAS = DESNZ / "2025/2030-portfolio/gas-ccgt__2030-central.json"
DATED = Path("tests/fixtures/pricing/dated-stub.json")
PORTFOLIO = Path("samples/portfolio/ten-technologies.json")
VERSION = "2026.12.19"


def _result(path):
    case = load_case(path)
    return calculate_lcoe(case.plant, case.scenario, case.financial)


def _run(*args):
    result = CliRunner().invoke(main, list(map(str, args)), catch_exceptions=False)
    if result.exit_code:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def _summary(result):
    return {
        "lcoe_gbp_per_mwh": result.lcoe_gbp_per_mwh,
        "annualised_fixed_cost_gbp_per_kw_year": (
            result.annualised_fixed_cost_gbp_per_kw_year
        ),
        "discounted_generation_mwh": float(
            result.annual_cashflows.discounted_generation_mwh.sum()
        ),
        "cost_breakdown_gbp_per_mwh": result.cost_breakdown_gbp_per_mwh.to_dict(),
    }


def desnz(inputs, _work, *, cases=None):
    if cases is not None:
        return {name: _summary(_result(inputs / DESNZ / name)) for name in cases}
    return {
        path.relative_to(inputs / DESNZ).as_posix(): _summary(_result(path))
        for path in sorted((inputs / DESNZ).rglob("*.json"))
    }


def portfolio(inputs, _work):
    path = inputs / PORTFOLIO
    members = calculate_portfolio(path)
    output = _run("portfolio", path, "--json")
    for case in output.values():
        provenance = case["provenance"]
        if provenance["market_data_csv"] is not None:
            market_path = Path(provenance["market_data_csv"])
            provenance["market_data_csv"] = market_path.relative_to(inputs).as_posix()
    return {
        "python_order": list(members),
        "python": {
            name: {**_summary(member.result), "finance": asdict(member.finance)}
            for name, member in members.items()
        },
        "cli_order": list(output),
        "cli": output,
    }


def cli_json(inputs, _work):
    return _run("run", inputs / GAS, "--compare", inputs / DATED, "--json")


def dated_tariffs(inputs, _work):
    return asdict(_result(inputs / DATED).tariffs)


def audit_csv(inputs, work):
    audit = work / "audit.csv"
    _run("run", inputs / DATED, "--json", "--inflation-audit-csv", audit)
    return audit.read_text(encoding="utf-8")


def undated_audit(inputs, work):
    audit = work / "audit.csv"
    ledger = work / "ledger.csv"
    result = CliRunner().invoke(
        main,
        [
            "run",
            str(inputs / GAS),
            "--json",
            "--csv",
            str(ledger),
            "--inflation-audit-csv",
            str(audit),
        ],
        catch_exceptions=False,
    )
    return {
        "exit_code": result.exit_code,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "ledger_created": ledger.exists(),
        "audit_created": audit.exists(),
    }


CAPTURES = {
    "desnz": desnz,
    "portfolio": portfolio,
    "cli-json": cli_json,
    "dated-tariffs": dated_tariffs,
    "undated-audit": undated_audit,
}


def _capture_from_wheel(inputs, output):
    release = distribution("lconrg-uk")
    installed = Path(release.locate_file("lconrg/__init__.py")).resolve()
    imported = Path(lconrg.__file__).resolve()
    if (
        not sys.flags.isolated
        or sys.prefix == sys.base_prefix
        or release.version != VERSION
        or imported != installed
        or not imported.is_relative_to(Path(sys.prefix).resolve())
        or imported.is_relative_to(Path(__file__).resolve().parents[1])
    ):
        raise SystemExit(f"Expected isolated {VERSION} wheel install, found {imported}")
    print(f"Capturing lconrg-uk {release.version} from {imported}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for name, capture in CAPTURES.items():
            value = capture(inputs, work)
            (output / f"{name}.json").write_text(
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        (output / "audit.csv").write_text(
            audit_csv(inputs, work), encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    _capture_from_wheel(*map(Path, sys.argv[1:]))

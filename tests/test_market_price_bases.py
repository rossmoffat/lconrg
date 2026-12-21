"""Reconcile source price explanations and preserve them in offline exports."""

import csv
import json
from dataclasses import replace
from io import StringIO

import pytest
from click.testing import CliRunner

from lconrg import MarketPriceBasis, calculate_lcoe, load_case
from lconrg.cli import main

from .test_dated_pricing import settings

FUEL = "fuel_price_gbp_per_mwh"
CARBON = "carbon_price_gbp_per_tonne"
BOTH = "price_base_year,price_base_date"


def _write_case(tmp_path, columns, cells):
    payload = settings(
        inflation_actuals={
            "source": "uk_cpi",
            "vintage": "synthetic",
            "months": {
                "2025-12": 90,
                **{f"2026-{m:02}": 100 if m <= 7 else 110 for m in range(1, 13)},
            },
        },
        inflation_forecast=0,
    )
    payload["plant"].update(
        start_year=2027,
        lifetime_years=2,
        price_base_date="2025-12",
        fuel_carbon_intensity_t_per_mwh=1,
    )
    payload["financial"].update(base_year=2025, price_base_year=2025)
    payload["financial"]["dated"].update(
        valuation_date="2025-12-30", reporting_price_date="2025-12"
    )
    source = tmp_path / "curve.csv"
    if columns is None:
        payload["scenario"].update({FUEL: {2027: 10, 2028: 20}, CARBON: 2})
    else:
        payload["scenario"]["market_data_csv"] = str(source)
        source.write_text(
            f"year,price_basis,{columns},{FUEL},{CARBON}\n"
            f"2027,{cells[0]},10,2\n"
            f"2028,{cells[1]},20,2\n",
            encoding="utf-8",
        )
    case = tmp_path / "case.json"
    case.write_text(json.dumps(payload), encoding="utf-8")
    return case, source


def _invoke(*args):
    result = CliRunner().invoke(main, list(map(str, args)), terminal_width=180)
    assert result.exit_code == 0, result.output
    return result.stdout


@pytest.mark.parametrize(
    ("columns", "cells", "basis", "month", "reason", "ignored", "index_factor"),
    [
        (
            "price_base_date",
            ("real,2026-07", "real,2026-07"),
            "real",
            "2026-07",
            "explicit_month",
            (),
            1.10,
        ),
        (
            BOTH,
            ("real,2026,2026-07", "real,2026,2026-07"),
            "real",
            "2026-07",
            "explicit_month",
            (),
            1.10,
        ),
        (
            BOTH,
            ("real,2026,2026-07", "real,2025,2026-07"),
            "real",
            "2026-07",
            "explicit_month",
            (2025,),
            1.10,
        ),
        (
            "price_base_year",
            ("real,2025", "real,2025"),
            "real",
            "2025-12",
            "year_to_december",
            (),
            110 / 90,
        ),
        (
            "price_base_year",
            ("nominal,", "nominal,"),
            "nominal",
            None,
            "nominal_no_uplift",
            (),
            1,
        ),
        (None, (), "real", "2025-12", "inherited_default", (), 110 / 90),
    ],
)
def test_market_basis_live_and_replay(
    tmp_path, columns, cells, basis, month, reason, ignored, index_factor
):
    path, source = _write_case(tmp_path, columns, cells)
    case = load_case(path)
    priced = calculate_lcoe(case.plant, case.scenario, case.financial)
    assert priced.annual_cashflows.fuel_gbp.tolist() == pytest.approx(
        [366 * 10 * index_factor, 366 * 20 * index_factor], abs=1e-9, rel=0
    )
    assert priced.annual_cashflows.carbon_emissions_gbp.tolist() == pytest.approx(
        [366 * 2 * index_factor] * 2, abs=1e-9, rel=0
    )
    assert priced.pricing_metadata.reporting_price_date == "2025-12"
    assert priced.pricing_metadata.valuation_date == "2025-12-30"
    expected = MarketPriceBasis(
        source="market_csv" if columns is not None else "inline",
        basis=basis,
        price_base_year=int(month[:4]) if month else None,
        price_base_month=month,
        reason=reason,
        ignored_legacy_years=ignored,
        base_cpi_source="actual" if month else None,
    )
    assert priced.market_price_bases == {FUEL: expected, CARBON: expected}

    snapshot, audit = tmp_path / "replay.json", tmp_path / "audit.csv"
    json_output = _invoke(
        "run",
        path,
        "--json",
        "--replay-manifest",
        snapshot,
        "--inflation-audit-csv",
        audit,
    )
    explanations = json.loads(json_output)["Base"]["market_price_bases"]
    assert (
        MarketPriceBasis(
            **{
                **explanations[FUEL],
                "ignored_legacy_years": tuple(
                    explanations[FUEL]["ignored_legacy_years"]
                ),
            }
        )
        == expected
    )
    assert str(tmp_path) not in json_output
    audit_text = audit.read_text(encoding="utf-8")
    market_rows = [
        row for row in csv.DictReader(StringIO(audit_text)) if row["market_price_bases"]
    ]
    assert len(market_rows) == 2
    for row in market_rows:
        assert json.loads(row["market_price_bases"]) == explanations
        assert row["base_cpi_source"] == ("actual" if month else "")
        assert row["payment_cpi_source"] == ("forecast" if month else "")

    if ignored:
        message = "price_base_date took precedence over price_base_year 2025"
        assert message in _invoke("run", path)
        portfolio = tmp_path / "portfolio.json"
        portfolio.write_text(
            json.dumps({"cases": {"Test": {"case_file": path.name}}}),
            encoding="utf-8",
        )
        assert message in _invoke("portfolio", portfolio)
        summary = json.loads(_invoke("portfolio", portfolio, "--json"))
        assert summary["Test"]["market_price_bases"] == explanations

        inline = replace(case.scenario, fuel_price_gbp_per_mwh=42)
        updated = calculate_lcoe(case.plant, inline, case.financial)
        assert updated.market_price_bases[FUEL].source == "inline"
        assert not updated.market_price_bases[FUEL].ignored_legacy_years
        assert updated.market_price_bases[CARBON] == expected

    path.unlink()
    if columns is not None:
        source.unlink()
    audit.unlink()
    assert json_output == _invoke(
        "replay", snapshot, "--json", "--inflation-audit-csv", audit
    )
    assert audit_text == audit.read_text(encoding="utf-8")


@pytest.mark.parametrize("bad_date", ["2026-13", "2026-7"])
def test_invalid_explicit_market_month_is_rejected_on_second_row(tmp_path, bad_date):
    path, _ = _write_case(
        tmp_path, BOTH, ("real,2026,2026-07", f"real,2025,{bad_date}")
    )
    with pytest.raises(ValueError, match="line 3.*price_base_date.*YYYY-MM"):
        load_case(path)

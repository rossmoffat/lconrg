"""Public end-to-end commercial settlement and annual receipt controls."""

import json
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import calculate_measure
from lconrg.cli import main

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
EXAMPLE = SAMPLES / "commercial_settlement"


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    target = tmp_path_factory.mktemp("commercial") / "output"
    subprocess.run(  # noqa: S603
        [sys.executable, str(EXAMPLE / "walkthrough.py"), str(target)], check=True
    )
    return target


def read(outputs, name):
    return json.loads((outputs / f"{name}.json").read_bytes())


def cli(*args):
    result = CliRunner().invoke(main, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


@pytest.mark.parametrize(
    "command,input_file,expected",
    [
        ("settle-schedule", "gb-schedule-request", "gb-schedule-python"),
        ("settle-power", "gb-request", "gb-python"),
        ("settle-power", "ie-request", "ie-python"),
        ("settle-concession", EXAMPLE / "availability.json", "availability-python"),
        (
            "settle-concession",
            SAMPLES / "concessions/water-service.json",
            "throughput-python",
        ),
    ],
)
def test_public_settlement_parity(outputs, command, input_file, expected):
    if isinstance(input_file, str):
        input_file = outputs / f"{input_file}.json"
    assert cli(command, input_file) == read(outputs, expected)


@pytest.mark.parametrize(
    "case,quantities,accruals,receipts",
    [
        ("gb", [5, 5, 0, 0], [220, 115, 0, 0], [80, 140, 130, -15]),
        ("ie", [3, 3, 0], [120, 30, 0], [0, 170, -20]),
        ("availability", [0, 0, 0], [140, 200, 0], [0, 140, 200]),
        ("throughput", [700, 1100, 0, 0], [2500, 3950, 0, 0], [0, 2500, 0, 3950]),
    ],
)
def test_invoice_trace(outputs, case, quantities, accruals, receipts):
    physical = read(outputs, f"{case}-physical")
    trace = read(outputs, f"{case}-trace")
    by_source = defaultdict(list)
    for line in trace:
        assert line["gross"] + line["adjustment"] == line["amount"]
        assert bool(line["adjustment_id"]) == bool(line["adjustment"])
        assert line["payment_year"] == int(line["payment_date"][:4])
        assert line["payment_date"] >= line["accrual_date"]
        assert line["invoice_id"] == (
            f"{case}/invoice/{line['billing_source']}/{line['accrual_date']}/{line['payment_date']}"
        )
        by_source[line["physical_id"]].append(line)

    for field in ("settlement_line_id", "invoice_line_id", "receipt_id"):
        assert len({line[field] for line in trace}) == len(trace)
    assert len({line["adjustment_id"] for line in trace if line["adjustment"]}) == sum(
        bool(line["adjustment"]) for line in trace
    )

    power = case in ("gb", "ie")
    for key, row in physical.items():
        assert len(row["lines"]) == len(by_source[key])
        for settled, linked in zip(row["lines"], by_source[key], strict=True):
            assert linked["accrual_date"] == row["accrual_date"]
            assert linked["amount"] == settled["amount"]
            if power:
                assert linked["payment_date"] == settled["payment_date"]
                assert linked["quantity"] == settled["quantity_mwh"]
                assert linked["unit"] == "MWh"
                contract = settled["contract_id"] or "market"
            else:
                assert linked["payment_date"] == row["period"]["payment_date"]
                assert linked["quantity"] == settled["quantity"]
                assert linked["unit"] == settled["unit"]
                contract = (
                    "road-availability" if case == "availability" else "water-service"
                )
            component = (
                settled["component"].replace("_", "-")
                if power
                else settled["component"]
            )
            assert linked["billing_source"] == contract
            assert linked["stream_id"] == f"{contract}-{component}"
        if power:
            assert (
                sum(
                    item["quantity_mwh"]
                    for item in row["lines"]
                    if item["component"] in {"merchant_sale", "ppa_sale", "cfd_sale"}
                )
                == row["energy_mwh"]
            )

    allowed_sources = set(physical)
    if case == "gb":
        contracts = read(outputs, "gb-contract-inputs")
        allowed_sources.update(contracts)
        for key, inputs in contracts.items():
            (line,) = by_source[key]
            for field in (
                "stream_id",
                "quantity",
                "unit",
                "accrual_date",
                "payment_date",
            ):
                assert line[field] == inputs[field]
            assert line["amount"] == inputs["quantity"] * inputs["rate"]
    assert by_source.keys() <= allowed_sources

    _assert_months(outputs, case, physical, trace, quantities, accruals, receipts)


def _assert_months(outputs, case, physical, trace, quantities, accruals, receipts):
    power = case in ("gb", "ie")
    accrual_by_month = defaultdict(float)
    cash_by_month = defaultdict(float)
    for line in trace:
        if line["physical_id"] in physical:
            accrual_by_month[line["accrual_date"][:7]] += line["amount"]
            cash_by_month[line["payment_date"][:7]] += line["amount"]
    months = read(outputs, f"{case}-python")["months"]
    date_key, quantity_key, accrual_key, cash_key = (
        ("month_start", "energy_mwh", "accrued_revenue", "settled_cash")
        if power
        else ("month", "delivered_volume", "accrued_amount", "cash_amount")
    )
    assert [row[quantity_key] for row in months] == quantities
    assert [row[accrual_key] for row in months] == accruals
    assert [row[cash_key] for row in months] == receipts
    assert [accrual_by_month[row[date_key][:7]] for row in months] == accruals
    assert [cash_by_month[row[date_key][:7]] for row in months] == receipts


def test_annual_quote_round_trip(outputs):
    project = outputs / "gb-project.json"
    target = "capacity-contract"
    quote_args = (
        "--measure",
        "capacity-break-even",
        "--target",
        target,
        "--start-year",
        2032,
        "--term-years",
        1,
        "--json",
    )
    quote = cli("portfolio", project, *quote_args)
    assert quote == read(outputs, "gb-quote-python")
    base = cli("portfolio", project, "--measure", "project-npv", "--json")
    assert base == read(outputs, "gb-npv-python")
    gb_source = read(outputs, "gb-schedule-python")
    assert [row["grid_export_mwh"] for row in gb_source["intervals"]] == [
        row["energy_mwh"] for row in read(outputs, "gb-python")["intervals"]
    ]
    thermal = [
        row for interval in gb_source["intervals"] for row in interval["thermal"]
    ]
    assert sum(row["fuel_mwh_th"] for row in thermal) == 20
    assert sum(row["emissions_tco2e"] for row in thermal) == pytest.approx(4, abs=1e-12)

    expected = {
        "ancillary": {"2032": 30, "2033": 25},
        "capacity-contract": {"2031": 80, "2032": 120, "2033": 100},
        "cfd-cfd-difference": {"2032": -15},
        "cfd-cfd-sale": {"2032": 45},
        "market-merchant-sale": {"2031": 80, "2032": 85},
        "ppa-ppa-sale": {"2032": 150},
        "ppa-ppa-shortfall": {"2032": -10},
    }
    monthly = defaultdict(float)
    for line in read(outputs, "gb-trace"):
        monthly[line["payment_date"][:7] + "-01", line["stream_id"]] += line["amount"]
    bridge = read(outputs, "gb-monthly-bridge")
    assert {
        (row["payment_month"], row["stream_id"]): row["amount"] for row in bridge
    } == monthly
    by_year = defaultdict(lambda: defaultdict(float))
    for row in bridge:
        by_year[row["stream_id"]][row["payment_month"][:4]] += row["amount"]
    assert by_year == expected
    assert {stream: row["cash"] for stream, row in base["receipts"].items()} == expected

    for row, year, revenue, opex, capex in zip(
        base["annual_cashflows"],
        [2031, 2032, 2033],
        [160, 405, 125],
        [0, 70, 10],
        [500, 0, 0],
        strict=True,
    ):
        assert row["year"] == year
        assert (row["revenue"], row["operating_costs"], row["capex"]) == (
            revenue,
            opex,
            capex,
        )
        discount = Fraction(10, 11) ** (year - 2031)
        assert row["discount_factor"] == pytest.approx(
            float(discount), abs=1e-12, rel=0
        )
        assert row["discounted_net_cash"] == pytest.approx(
            float((revenue - opex - capex) * discount), abs=1e-10, rel=0
        )
    assert base["npv"] == pytest.approx(float(Fraction(7210, 121)), abs=1e-10, rel=0)
    replacement = quote["quote"]
    assert replacement["billed_kw"] == {"2032": 600}
    assert replacement["residual_cost_pv"] == pytest.approx(
        float(Fraction(5990, 121)), abs=1e-10, rel=0
    )
    assert replacement["discounted_kw_years"] == pytest.approx(
        float(Fraction(6000, 11)), abs=1e-10, rel=0
    )
    assert replacement["rate_per_kw_year"] == pytest.approx(
        float(Fraction(599, 6600)), abs=1e-12, rel=0
    )
    assert replacement["repriced_npv"] == pytest.approx(0, abs=1e-10, rel=0)

    edited = read(outputs, "gb-project")
    schedule = edited["cases"]["gb"]["annual_receipts"]["streams"][target][
        "price_per_kw_year"
    ]
    schedule["2032"] = replacement["rate_per_kw_year"]
    assert read(outputs, "gb-repriced") == edited
    repriced = cli(
        "portfolio", outputs / "gb-repriced.json", "--measure", "project-npv", "--json"
    )
    assert repriced == read(outputs, "gb-repriced-python")
    expected[target]["2032"] = replacement["rate_per_kw_year"] * 600
    assert {
        stream: row["cash"] for stream, row in repriced["receipts"].items()
    } == expected
    assert repriced["npv"] == pytest.approx(0, abs=1e-10, rel=0)


def test_rejects_unresolved_nonlinear_quote(outputs, tmp_path):
    raw = read(outputs, "gb-project")
    raw["cases"]["gb"]["annual_receipts"]["streams"]["capacity-contract"][
        "cap_per_kw_year"
    ] = 0.07
    invalid = tmp_path / "capped.json"
    invalid.write_text(json.dumps(raw), encoding="utf-8")
    options = {"measure": "capacity-break-even", "start_year": 2032, "term_years": 1}
    with pytest.raises(ValueError, match="cap_per_kw_year"):
        calculate_measure(invalid, target="capacity-contract", **options)
    result = CliRunner().invoke(
        main,
        [
            "portfolio",
            str(invalid),
            "--measure",
            "capacity-break-even",
            "--target",
            "capacity-contract",
            "--start-year",
            "2032",
            "--term-years",
            "1",
            "--json",
        ],
    )
    assert result.exit_code == 1
    assert "cap_per_kw_year" in result.output
    with pytest.raises(ValueError, match="capacity"):
        calculate_measure(
            outputs / "gb-project.json", target="cfd-cfd-difference", **options
        )

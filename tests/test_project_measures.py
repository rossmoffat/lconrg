"""Reconcile the named annual project measures against independent controls."""

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from click.testing import CliRunner

from lconrg import (
    MeteredInterval,
    calculate_measure,
    calculate_portfolio,
    load_portfolio,
    load_replay,
    settle_metered_intervals,
)
from lconrg.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "samples/portfolio/named-capacity.json"
YEARS = range(2030, 2055)


def quote(portfolio=SAMPLE, start=2030, term=25, **kwargs):
    return calculate_measure(
        portfolio,
        measure="capacity-break-even",
        start_year=start,
        term_years=term,
        **kwargs,
    )


def changed_sample(tmp_path, change):
    document = json.loads(SAMPLE.read_text())
    change(document["cases"]["ccgt"])
    path = tmp_path / "ccgt.json"
    path.write_text(json.dumps(document))
    return path


@pytest.mark.parametrize(
    ("start", "term", "weight", "rate"),
    [
        (2030, 25, 6725108.998810805, 6.781915505151636),
        (2030, 15, 5392471.573393615, 2.279694049402959),
        (2035, 15, 3670025.543333859, -8.383583446698346),
    ],
)
def test_real_ccgt_shared_ledger_and_quote(start, term, weight, rate):
    result = quote(SAMPLE, start, term)
    ledger = result.base.annual_cashflows
    assert result.npv == pytest.approx(122518603.97740033, abs=0.01, rel=0)
    assert result.discount_rate_source == "shared"
    assert result.price_base_year == 2026 and result.valuation_year == 2029
    assert ledger.loc[2028:2029, "capex"].tolist() == [200_000_000, 280_000_000]
    assert ledger.loc[2042, "major_maintenance"] == 25_000_000
    assert ledger.loc[2055, "decommissioning"] == 15_000_000
    assert ledger.loc[2030:2054, "generation_mwh"].to_list() == [3348072] * 25
    assert ledger.loc[2030:2054, "operating_costs"].to_list() == pytest.approx(
        [241342932] * 25, abs=1e-5, rel=0
    )
    assert result.receipts["market"]["cash"]["2030"] == 284586120
    assert result.receipts["capacity-contract"]["cash"]["2030"] == 15750000
    assert result.receipts["capacity-contract"]["billed_kw"] == dict.fromkeys(
        map(str, YEARS), 630_000
    )
    assert ledger.loc[2030:2054, "revenue"].tolist() == [300336120] * 25
    assert ledger.loc[2030, "discount_factor"] == pytest.approx(1 / 1.08)
    assert result.quote.discounted_kw_years == pytest.approx(weight, abs=1e-6, rel=0)
    assert result.quote.rate_per_kw_year == pytest.approx(rate, abs=1e-9, rel=0)
    assert result.quote.repriced_npv == pytest.approx(0, abs=0.01, rel=0)
    assert result.quote.assumed_rate_per_kw_year == 25
    assert result.quote.difference_per_kw_year == pytest.approx(
        rate - 25, abs=1e-9, rel=0
    )
    assert (
        result.quote.discounted_kw_years * result.quote.rate_per_kw_year
        == pytest.approx(result.quote.residual_cost_pv, abs=0.01, rel=0)
    )


def test_control_and_missing_forecast(tmp_path):
    def synthetic(case):
        del case["plant"], case["shared_annual_costs"], case["scenario"]
        case["dcf"].update(
            base_year=2029,
            discount_rate=0.08,
            discount_rate_basis="real",
            capex={"2029": 9218000},
            operating_costs=dict.fromkeys(YEARS, 300336120),
        )
        case["annual_receipts"]["streams"]["capacity-contract"]["contracted_mw"] = 700
        case["annual_receipts"]["streams"]["market"] = {
            "kind": "energy",
            "source": "Synthetic control receipts",
            "cash": dict.fromkeys(YEARS, 284586120),
        }

    manifest = changed_sample(tmp_path, synthetic)
    result = quote(manifest)
    assert result.npv == -9218000
    assert result.quote.rate_per_kw_year == pytest.approx(
        26.370684103652448, abs=1e-9, rel=0
    )
    assert result.quote.repriced_npv == pytest.approx(0, abs=0.01, rel=0)
    entries = load_portfolio(manifest)
    block = entries["ccgt"].annual_receipts
    block["streams"]["capacity-contract"].pop("price_per_kw_year")
    result_without_forecast = quote(entries)
    assert result_without_forecast.npv is None
    assert result_without_forecast.quote == replace(
        result.quote, assumed_rate_per_kw_year=None, difference_per_kw_year=None
    )
    with pytest.raises(ValueError, match="Forecast prices are missing"):
        quote(entries, term=15)
    with pytest.raises(ValueError, match="Forecast prices are missing"):
        calculate_measure(entries, measure="project-npv")


def test_only_target_window_is_replaced():
    initial = quote(SAMPLE, term=15)
    entries = load_portfolio(SAMPLE)
    streams = entries["ccgt"].annual_receipts["streams"]
    target = streams["capacity-contract"]
    target["price_per_kw_year"] = dict.fromkeys(map(str, YEARS), 25)
    target["price_per_kw_year"]["2030"] = 0
    repriced = quote(entries, term=15)
    assert repriced.npv < initial.npv
    assert repriced.quote.rate_per_kw_year == initial.quote.rate_per_kw_year
    assert repriced.quote.assumed_rate_per_kw_year is None
    full = quote(entries)
    target["price_per_kw_year"]["2045"] = 26
    changed = quote(entries, term=15)
    assert changed.quote.rate_per_kw_year == pytest.approx(
        initial.quote.rate_per_kw_year
        - 630000 / 1.08**16 / initial.quote.discounted_kw_years,
        abs=1e-12,
        rel=0,
    )
    assert quote(entries).quote.rate_per_kw_year == full.quote.rate_per_kw_year

    streams["second"] = {
        "kind": "capacity",
        "source": "Separate paid contract",
        "billed_kw": {"2030": 10000},
        "price_per_kw_year": 100,
    }
    streams["services"] = {
        "kind": "ancillary",
        "source": "Service",
        "cash": {"2030": -2000},
    }
    with pytest.raises(ValueError, match="Select one named capacity"):
        quote(entries)
    selected = quote(entries, term=15, target="capacity-contract")
    assert selected.quote.rate_per_kw_year == pytest.approx(
        changed.quote.rate_per_kw_year
        - 998000 / 1.08 / changed.quote.discounted_kw_years,
        abs=1e-12,
        rel=0,
    )


def test_cli_and_loaded_entries_match_and_legacy_replay_still_works(tmp_path):
    runner = CliRunner()
    for measure, options, kwargs in (
        ("project-npv", [], {}),
        (
            "capacity-break-even",
            [
                "--target",
                "capacity-contract",
                "--start-year",
                "2030",
                "--term-years",
                "15",
            ],
            {"target": "capacity-contract", "start_year": 2030, "term_years": 15},
        ),
    ):
        result = calculate_measure(load_portfolio(SAMPLE), measure=measure, **kwargs)
        args = ["portfolio", str(SAMPLE), "--measure", measure, *options]
        invocation = runner.invoke(main, [*args, "--json"])
        assert invocation.exit_code == 0, invocation.output
        assert json.loads(invocation.output) == result.to_dict()
        human = runner.invoke(main, args)
        assert human.exit_code == 0
        assert "122,518,603.98" in human.output
        if options:
            assert "2.27969405 per billed kW-year" in human.output

    replay_path = tmp_path / "replay.json"
    request = ["portfolio", str(SAMPLE), "--replay-manifest", str(replay_path)]
    rejected = runner.invoke(main, [*request, "--measure", "project-npv"])
    assert rejected.exit_code != 0 and not replay_path.exists()
    legacy = runner.invoke(main, [*request, "--dcf", "--json"])
    assert legacy.exit_code == 0, legacy.output
    entries = load_replay(replay_path).entries
    replayed = calculate_portfolio(entries, include_dcf=True)["ccgt"].dcf
    assert replayed.npv == calculate_measure(SAMPLE, measure="project-npv").npv


@pytest.mark.parametrize(
    ("modify", "error"),
    [
        (lambda case: case["dcf"].update(revenue={}), "conflicts with aggregate"),
        (
            lambda case: case["annual_receipts"].update(price_base_year=2027),
            "price_base_year",
        ),
        (
            lambda case: case["annual_receipts"].update(currency="USD"),
            "must match dcf.currency",
        ),
        (
            lambda case: case["annual_receipts"].update(schema_version=True),
            "schema_version",
        ),
        (
            lambda case: case["annual_receipts"]["streams"]["capacity-contract"].update(
                contracted_mw=-1
            ),
            "nonnegative",
        ),
        (
            lambda case: case["annual_receipts"]["streams"]["market"].update(
                achieved_price_per_mwh={"2030": 85}
            ),
            "supported payment years",
        ),
    ],
)
def test_invalid_named_receipts(tmp_path, modify, error):
    with pytest.raises(ValueError, match=error):
        quote(changed_sample(tmp_path, modify))


def test_payment_year_from_metered_cash_only(tmp_path):
    start_day, end_day, pay_day = (
        date(2029, 12, 31),
        date(2030, 1, 1),
        date(2030, 1, 15),
    )
    start = datetime(2029, 12, 31, tzinfo=UTC)
    intervals = (
        MeteredInterval(
            start + timedelta(hours=i),
            start + timedelta(hours=i + 1),
            energy=1,
            price_per_mwh=40,
            payment_date=pay_day,
        )
        for i in range(24)
    )
    metered = settle_metered_intervals(
        intervals,
        first_day=start_day,
        end_day=end_day,
        calendar="GB",
        currency="GBP",
        energy_unit="MWh",
        interval_minutes=60,
        pricing_resolution_minutes=60,
    )
    assert metered.months[0].accrued_revenue == 960
    assert metered.months[1].settled_cash == 960

    def nominal(case):
        del case["plant"], case["scenario"], case["shared_annual_costs"]
        case["dcf"].update(
            cash_flow_basis="nominal",
            base_year=2029,
            discount_rate=0.08,
            discount_rate_basis="nominal",
            capex={"2029": 1000},
        )
        receipts = case["annual_receipts"]
        del receipts["price_base_year"]
        receipts.update(
            cash_flow_basis="nominal",
            streams={
                "metered": {
                    "kind": "energy",
                    "source": "GB metered settlement by payment year",
                    "cash": {str(pay_day.year): metered.months[1].settled_cash},
                },
                "capacity": {
                    "kind": "capacity",
                    "source": "Separate nominal contract",
                    "billed_kw": {"2030": 10},
                    "price_per_kw_year": 0,
                },
            },
        )

    result = quote(changed_sample(tmp_path, nominal), term=1)
    assert result.base.annual_cashflows["revenue"].tolist() == [0, 960]
    assert result.quote.assumed_rate_per_kw_year == 0
    assert result.quote.rate_per_kw_year == pytest.approx(12)
    assert result.quote.repriced_npv == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize(
    ("cash", "billed_kw", "assumed", "capex", "error"),
    [
        ([1e16, 1], 1, 0, 0, None),
        ([], 0.1, -1e308, 1e307, "Capacity rate difference"),
        ([1e308, 1e308], 1, 0, 0, "Named receipts exceed"),
    ],
)
def test_reject_unrepresentable_replacement(cash, billed_kw, assumed, capex, error):
    from lconrg import DCFProject, PortfolioEntry

    project = DCFProject(
        currency="GBP",
        base_year=2030,
        discount_rate=0,
        cash_flow_basis="nominal",
        discount_rate_basis="nominal",
        capex={2030: capex},
    )
    streams = {
        f"other-{i}": {
            "kind": "other",
            "source": f"Receipt {i}",
            "cash": {2030: amount},
        }
        for i, amount in enumerate(cash)
    }
    streams["capacity"] = {
        "kind": "capacity",
        "source": "Control",
        "billed_kw": {2030: billed_kw},
        "price_per_kw_year": assumed,
    }
    entries = {
        "control": PortfolioEntry(
            dcf_project=project,
            annual_receipts={
                "schema_version": 1,
                "currency": "GBP",
                "cash_flow_basis": "nominal",
                "streams": streams,
            },
        )
    }
    if error is not None:
        with pytest.raises(ValueError, match=error):
            quote(entries, term=1)
        return
    result = quote(entries, term=1)
    assert result.quote.repriced_npv == 1
    streams["capacity"]["price_per_kw_year"] = result.quote.rate_per_kw_year
    assert (
        calculate_measure(entries, measure="project-npv").npv
        == result.quote.repriced_npv
    )


@pytest.fixture
def contracted_control(tmp_path):
    def minimal_case(case):
        del case["plant"], case["shared_annual_costs"], case["scenario"]
        case["dcf"].update(
            base_year=2030,
            discount_rate=0.1,
            discount_rate_basis="nominal",
            cash_flow_basis="nominal",
            capex={"2030": 90_000},
        )
        block = case["annual_receipts"]
        del block["price_base_year"]
        block.update(
            cash_flow_basis="nominal",
            streams={
                "target": {
                    "kind": "capacity",
                    "source": "Synthetic contract",
                    "contracted_mw": {"2031": 100, "2032": 80, "2033": 60},
                    "eligibility_factor": {"2031": 0.8, "2032": 0.9, "2033": 0.7},
                    "paid_year_fraction": {"2031": 0.5, "2032": 1, "2033": 0},
                    "price_per_kw_year": {"2031": 40, "2032": 50},
                },
                "market": {
                    "kind": "energy",
                    "source": "Market sales",
                    "cash": {"2031": 15_000, "2032": 20_000},
                },
                "income": {"kind": "other", "source": "Income", "cash": {"2032": 3000}},
                "second": {
                    "kind": "capacity",
                    "source": "Second contract",
                    "billed_kw": {"2031": 100},
                    "price_per_kw_year": 15,
                },
            },
        )

    return load_portfolio(changed_sample(tmp_path, minimal_case))


def test_contracted_control_matches_explicit_capacity_and_reprices(contracted_control):
    entries = contracted_control
    streams = entries["ccgt"].annual_receipts["streams"]
    target = streams["target"]
    first = quote(entries, start=2031, term=1, target="target")
    full = quote(entries, start=2031, term=3, target="target")
    assert first.npv == pytest.approx(529_225_000 / 121, rel=0, abs=1e-6)
    assert first.base.annual_cashflows["revenue"].tolist() == [0, 1616500, 3623000, 0]
    assert first.receipts["target"]["billed_kw"] == {
        "2031": 40_000,
        "2032": 72_000,
        "2033": 0,
    }
    assert first.receipts["second"]["billed_kw"] == {"2031": 100}
    assert first.quote.billed_kw == {2031: 40_000}
    assert full.quote.billed_kw == {2031: 40_000, 2032: 72_000, 2033: 0}
    assert first.quote.discounted_kw_years == pytest.approx(
        400_000 / 11, rel=0, abs=1e-8
    )
    assert full.quote.discounted_kw_years == pytest.approx(
        11_600_000 / 121, rel=0, abs=1e-8
    )
    assert first.quote.rate_per_kw_year == pytest.approx(-14129 / 176, rel=0, abs=1e-10)
    assert full.quote.rate_per_kw_year == pytest.approx(271 / 464, rel=0, abs=1e-10)
    assert first.quote.repriced_npv == pytest.approx(0, abs=1e-6)
    assert full.quote.repriced_npv == pytest.approx(0, abs=1e-6)
    assert calculate_measure(entries, measure="project-npv").receipts == first.receipts

    target["price_per_kw_year"]["2032"] = 51
    changed = quote(entries, start=2031, term=1, target="target")
    assert changed.quote.rate_per_kw_year == pytest.approx(
        first.quote.rate_per_kw_year - 18 / 11, rel=0, abs=1e-10
    )
    assert quote(
        entries, start=2031, term=3, target="target"
    ).quote.rate_per_kw_year == (full.quote.rate_per_kw_year)
    target["price_per_kw_year"]["2032"] = 50
    for field in ("contracted_mw", "eligibility_factor", "paid_year_fraction"):
        del target[field]
    target["billed_kw"] = first.receipts["target"]["billed_kw"]
    assert (
        quote(entries, start=2031, term=1, target="target").to_dict() == first.to_dict()
    )
    assert (
        quote(entries, start=2031, term=3, target="target").to_dict() == full.to_dict()
    )

    target["price_per_kw_year"]["2031"] = first.quote.rate_per_kw_year
    assert calculate_measure(entries, measure="project-npv").npv == pytest.approx(
        0, abs=1e-6
    )


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ({"billed_kw": {"2031": 40000}}, "Choose either billed_kw or calculated"),
        ({"contracted_mw": "plant"}, "requires a plant case"),
        ({"contracted_mw": {"2031": 100}}, "contracted_mw must cover.*missing"),
        ({"eligibility_factor": 1.01}, "eligibility_factor.*between 0 and 1"),
        ({"eligibility_factor": {"2030": 1}}, "eligibility_factor must cover.*extra"),
        (
            {"paid_year_fraction": {"2031": -0.01}},
            "paid_year_fraction.*between 0 and 1",
        ),
        ({"paid_year_fraction": {"2031": True}}, "paid_year_fraction.*finite number"),
        ({"paid_year_fraction": {"2031": 1, "02031": 1}}, "duplicate year 2031"),
        (
            {"contracted_mw": 1e308, "eligibility_factor": 1},
            "Billed capacity kW.*finite",
        ),
        (
            {"contracted_mw": 5e-324, "eligibility_factor": 1e-10},
            "supported numeric range",
        ),
    ],
)
def test_invalid_contracted_capacity(contracted_control, change, diagnostic):
    target = contracted_control["ccgt"].annual_receipts["streams"]["target"]
    target.update(change)
    # Scalar profiles isolate the paid-year fraction validation.
    if "paid_year_fraction" in change:
        target.update(contracted_mw=100, eligibility_factor=0.8)
    with pytest.raises(ValueError, match=diagnostic):
        quote(contracted_control, start=2031, term=1, target="target")


def test_missing_and_unpaid_years_require_explicit_treatment(contracted_control):
    target = contracted_control["ccgt"].annual_receipts["streams"]["target"]
    del target["eligibility_factor"]
    with pytest.raises(
        ValueError, match="Calculated capacity requires eligibility_factor"
    ):
        quote(contracted_control, start=2031, term=1, target="target")
    target["eligibility_factor"] = 0.8
    with pytest.raises(ValueError, match="every payment year"):
        quote(contracted_control, start=2031, term=4, target="target")
    with pytest.raises(ValueError, match="Discounted billed capacity must be positive"):
        quote(contracted_control, start=2033, term=1, target="target")


def test_explicit_billed_capacity_still_rejects_negative_kw(contracted_control):
    streams = contracted_control["ccgt"].annual_receipts["streams"]
    streams["target"] = {
        "kind": "capacity",
        "source": "Explicit quantity",
        "billed_kw": {"2031": -1},
    }
    with pytest.raises(ValueError, match="Billed capacity kW must be nonnegative"):
        quote(contracted_control, start=2031, term=1, target="target")


def test_billed_capacity_scales_before_rounding(contracted_control):
    target = contracted_control["ccgt"].annual_receipts["streams"]["target"]
    target.update(
        contracted_mw=1e300,
        eligibility_factor=1e-160,
        paid_year_fraction={"2031": 3e-167},
        price_per_kw_year=40,
    )
    result = calculate_measure(contracted_control, measure="project-npv")
    assert result.receipts["target"]["billed_kw"]["2031"] == pytest.approx(
        3e-24, abs=0, rel=1e-15
    )

"""Verify the published examples against independently worked values."""

from datetime import date
from pathlib import Path

import pytest

from docs.examples.international.reference_cases import gb_wind, irish_infrastructure
from lconrg import calculate_lcoe, capture_replay, load_replay

REL_TOL = ABS_TOL = 1e-12


def by_currency(opening, receipts, payments, closing):
    return dict(opening=opening, receipts=receipts, payments=payments, closing=closing)


def test_gb_wind_reference():
    result = gb_wind()
    assert result["annual_lcoe"] == pytest.approx(
        {
            "generation_mwh": 7008,
            "cost_gbp": 160_000,
            "pv_cost_gbp": 160_000,
            "gbp_per_mwh": 22.831050228310502,
        },
        rel=REL_TOL,
        abs=ABS_TOL,
    )
    check_payments(
        result,
        {
            "capital": (
                "GBP",
                "GBP",
                "2031-01-01",
                -120_000,
                -120_000,
                -120_000,
                -120_000,
                -120_000,
            ),
            "repair": (
                "USD",
                "GBP",
                "2031-03-02",
                -10_400,
                -8_320,
                -8_320,
                -8237.623762376238,
                -8134.064962004191,
            ),
            "maintenance": (
                "GBP",
                "GBP",
                "2031-12-31",
                -42_200,
                -42_200,
                -42_200,
                -40_000,
                -37044.84719993989,
            ),
        },
    )
    check_total(
        result["dated_core_annual"], (-162200, -162200, -160000, -157044.8471999399)
    )
    check_total(
        result["dated_costs_annual"],
        (-170520, -170520, -168237.62376237624, -165178.91216194408),
    )
    assert result["bank_minor"] == {
        "GBP": by_currency(20_000_000, 0, 17_052_000, 2_948_000),
        "USD": by_currency(0, 1_040_000, 1_040_000, 0),
    }


def test_irish_infrastructure_reference():
    result = irish_infrastructure()
    check_payments(
        result,
        {
            "draw": (
                "USD",
                "EUR",
                "2031-07-01",
                50_000,
                45_000,
                36_000,
                34951.45631067961,
                33955.98555318923,
            ),
            "equipment": (
                "USD",
                "EUR",
                "2031-07-01",
                -22_400,
                -20_160,
                -16_128,
                -15658.252427184467,
                -15212.281527828776,
            ),
            "maintenance": (
                "EUR",
                "EUR",
                "2031-12-31",
                -33_300,
                -33_300,
                -28_305,
                -26829.383886255924,
                -25557.69956740926,
            ),
            "repayment": (
                "USD",
                "EUR",
                "2031-12-31",
                -55_000,
                -44_000,
                -37_400,
                -35450.23696682465,
                -33769.93336234257,
            ),
        },
    )
    check_total(
        result["dated_costs_annual"],
        (-53460, -44433, -42487.63631344039, -40769.98109523804),
    )
    check_total(
        result["dated_financing_annual"],
        (1000, -1400, -498.7806561450329, 186.05219084666408),
    )
    check_total(
        result["dated_net_annual"],
        (-52460, -45833, -42986.41696958542, -40583.92890439137),
    )
    assert result["bank_minor"] == {
        "EUR": by_currency(5_000_000, 0, 3_330_000, 1_670_000),
        "USD": by_currency(3_000_000, 5_000_000, 7_740_000, 260_000),
    }


def check_payments(result, expected):
    amount_fields = (
        "nominal_transaction",
        "nominal_functional",
        "nominal_gbp",
        "real_gbp",
        "pv_gbp",
    )
    actual = result["dated_payments"]
    assert actual.keys() == expected.keys()
    for name, (transaction, functional, settled_on, *amounts) in expected.items():
        row = actual[name]
        assert row["transaction_currency"] == transaction
        assert row["functional_currency"] == functional
        assert date.fromisoformat(row["settled_on"]) == date.fromisoformat(settled_on)
        assert [row[key] for key in amount_fields] == pytest.approx(
            amounts, rel=REL_TOL, abs=ABS_TOL
        )


def check_total(actual, expected):
    keys = ("nominal_functional", "nominal_gbp", "real_gbp", "pv_gbp")
    assert actual == pytest.approx(
        dict(zip(keys, expected, strict=True)), rel=REL_TOL, abs=ABS_TOL
    )


def test_gb_wind_replays_without_original_file(tmp_path):
    sample = (
        Path(__file__).resolve().parents[1] / "docs/examples/international/gb-wind.json"
    )
    source = tmp_path / "gb-wind.json"
    source.write_bytes(sample.read_bytes())
    _, manifest = capture_replay(source)
    replay_file = tmp_path / "manifest.json"
    replay_file.write_text(manifest, encoding="utf-8")
    source.unlink()

    entry = load_replay(replay_file).entries["Base"]
    lcoe = calculate_lcoe(entry.case.plant, entry.case.scenario, entry.case.financial)
    assert lcoe.lcoe_gbp_per_mwh == pytest.approx(
        22.831050228310502, rel=REL_TOL, abs=ABS_TOL
    )

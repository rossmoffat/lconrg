from dataclasses import replace
from io import BytesIO, StringIO

import pandas as pd
import pytest

from lconrg.market import load_market_profile
from lconrg.scenario import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe

FUEL = "fuel_price_gbp_per_mwh"
CARBON = "carbon_price_gbp_per_tonne"
HEADER = f"year,price_basis,price_base_year,{FUEL}\n"
DATED_HEADER = f"year,price_basis,price_base_year,price_base_date,{FUEL}\n"


def load(rows, *, start=2030, lifetime=2, header=HEADER):
    return load_market_profile(
        StringIO(header + rows), start_year=start, lifetime_years=lifetime
    )


def test_path_text_and_binary_stream_match(tmp_path):
    content = (
        "\ufeffyear,price_basis,price_base_year,"
        f"{CARBON},{FUEL},co2_transport_storage_gbp_per_tonne\r\n"
        '2031,real,2025,"0",25,10\r\n'
        "2029,real,2025,,,\r\n"
        "2030,real,2025,-4,20,10\r\n"
    )
    path = tmp_path / "market.csv"
    path.write_bytes(content.encode())
    for source in [path, str(path), StringIO(content), BytesIO(content.encode())]:
        profile = load_market_profile(source, start_year=2030, lifetime_years=2)
        assert profile.price_basis == "real"
        assert profile.price_base_year == 2025
        assert profile.prices[CARBON] == {2030: -4, 2031: 0}
        assert profile.prices[FUEL] == {2030: 20, 2031: 25}
        if isinstance(source, (StringIO, BytesIO)):
            assert not source.closed


@pytest.mark.parametrize(
    ("header", "rows", "message"),
    [
        (HEADER, "", "no data rows"),
        ("year,price_basis,price_base_year\n", "", "at least one market"),
        (HEADER.replace("year,", "price_basis,", 1), "", "Duplicate"),
        (HEADER.replace("price_base_year,", ""), "", "Missing.*price_base_year"),
        (HEADER.replace(FUEL, "fuel"), "", "Unknown.*fuel"),
        (HEADER, "2030,real,2025\n", "Expected 4 columns"),
        (HEADER, "2030,real,2025,10,15\n", "Expected 4 columns"),
        (HEADER, '2030,real,2025,"5\n', "unexpected end"),
        (HEADER, "2030.5,real,2025,10\n", "year must contain an integer"),
        (HEADER, "2030,real,,10\n", "real prices require price_base_year"),
        (HEADER, "2030,spot,,10\n", "price_basis must"),
        (HEADER, "2030,nominal,2030,10\n", "empty for nominal"),
        (DATED_HEADER, "2030,nominal,,2025-01,10\n", "empty for nominal"),
        (
            DATED_HEADER,
            "2030,real,2025,2025-13,10\n",
            "line 2.*price_base_date.*YYYY-MM",
        ),
        (
            DATED_HEADER,
            "2030,real,2025,2025-1,10\n",
            "line 2.*price_base_date.*YYYY-MM",
        ),
        (
            DATED_HEADER,
            "2030,real,2025,2025-01,10\n2031,real,2025,2025-02,10\n",
            "inconsistent",
        ),
        (
            DATED_HEADER.replace("price_base_year,", ""),
            "2030,real,,10\n",
            "line 2.*real prices require price_base_year or price_base_date",
        ),
        (HEADER, "2030,real,2025,4\n2020,nominal,,4\n", "inconsistent"),
        (HEADER, "2030,real,2025,4\n2020,real,2024,4\n", "inconsistent"),
        (HEADER, "2029,real,2025,4\n2029,real,2025,4\n", "Duplicate year 2029"),
        (HEADER, "2030,real,2025,4\n2032,real,2025,4\n", "Missing operating year 2031"),
    ],
)
def test_invalid_file_structure(header, rows, message):
    with pytest.raises(ValueError, match=message):
        load(rows, header=header)


@pytest.mark.parametrize("cell", ["", "x", "NaN", "-inf", "1e1000"])
def test_invalid_selected_prices(cell):
    with pytest.raises(ValueError, match=rf"line 2.*{FUEL}.*2030"):
        load(f"2030,real,2025,{cell}\n", lifetime=1)


@pytest.mark.parametrize("start,lifetime", [(True, 2), (2030, False), (2030, 1.5)])
def test_invalid_operating_window(start, lifetime):
    with pytest.raises(ValueError, match="(start_year|lifetime_years)"):
        load("", start=start, lifetime=lifetime)


def test_sparse_and_unreasonable_lifetime():
    with pytest.raises(ValueError, match="Missing operating year 2031"):
        load("2030,real,2025,10\n", lifetime=10**22)


def test_file_errors(tmp_path):
    path = tmp_path / "forecast.csv"
    with pytest.raises(OSError, match="forecast.csv"):
        load_market_profile(path, start_year=2030, lifetime_years=1)
    path.write_bytes(b"\xff")
    for source in [path, BytesIO(b"\xff")]:
        with pytest.raises(ValueError, match="forecast.csv|market CSV"):
            load_market_profile(source, start_year=2030, lifetime_years=1)


@pytest.mark.parametrize("basis", ["real", "nominal"])
def test_apply_matches_inline_and_keeps_other_financial_inputs(basis):
    price_year = "2020" if basis == "real" else ""
    profile = load(f"2030,{basis},{price_year},10\n", lifetime=1)
    plant = PlantSpec(1, 0.5, 2030, 1, capital_cost_gbp={2029: 500})
    scenario = Scenario(0.5, carbon_price_gbp_per_tonne=5)
    finance = FinancialAssumptions(
        2028, 0.05, inflation_rate=0.03, price_base_year=2020
    )
    imported_scenario, imported_finance = profile.apply(scenario, finance)
    actual = calculate_lcoe(plant, imported_scenario, imported_finance)
    expected = calculate_lcoe(
        plant,
        replace(scenario, fuel_price_gbp_per_mwh=10),
        replace(finance, price_basis_overrides={FUEL: basis}),
    )
    pd.testing.assert_frame_equal(actual.annual_cashflows, expected.annual_cashflows)
    assert actual.lcoe_gbp_per_mwh == expected.lcoe_gbp_per_mwh
    assert finance.price_basis_overrides == {}
    assert scenario.fuel_price_gbp_per_mwh == 0.0


def test_real_price_year_resolution():
    profile = load("2030,real,2020,10\n", lifetime=1)
    scenario = Scenario(1)
    finance = FinancialAssumptions(2029, 0.05)
    _, merged = profile.apply(scenario, finance)
    assert merged.price_base_year == 2020
    assert merged.inflation_rate is None
    with pytest.raises(ValueError, match="other real inputs"):
        profile.apply(scenario, replace(finance, inflation_rate=0.02))
    _, merged = profile.apply(
        scenario, replace(finance, inflation_rate=0.02, price_basis="nominal")
    )
    assert merged.price_base_year == 2020
    assert merged.price_basis == "nominal"
    with pytest.raises(ValueError, match="2020.*2021"):
        profile.apply(scenario, replace(finance, price_base_year=2021))
    with pytest.raises(ValueError, match=rf"{FUEL}.*real.*nominal"):
        profile.apply(
            scenario, replace(finance, price_basis_overrides={FUEL: "nominal"})
        )

import json
from dataclasses import FrozenInstanceError
from datetime import date

import pytest

from lconrg import calculate_lcoe, load_case, load_project, parse_case


@pytest.fixture
def gb():
    return {
        "schema_version": 1,
        "entity": {
            "id": "gb-power",
            "jurisdiction": "GB",
            "functional_currency": "GBP",
        },
        "reporting_currency": "GBP",
        "financing_currencies": [],
        "units": {
            "power": "MW_net",
            "generation": "MWh_net",
            "fuel": "MWh_HHV",
            "money": "major_currency_unit",
            "rates": "fraction",
        },
        "dates": {
            "valuation_date": "2030-12-31",
            "first_operating_date": "2030-01-01",
            "reporting_price_date": "2030-12",
            "year_end": "12-31",
        },
        "annual_lcoe": {
            "plant": {
                "capacity_mw": 2,
                "efficiency": 0.5,
                "availability": 0.8,
                "start_year": 2030,
                "lifetime_years": 1,
                "capital_cost_gbp": {"2030": 240},
                "fixed_opex_gbp": 80,
            },
            "scenario": {
                "load_factor": 0.5,
                "hours_in_year": 100,
                "fuel_price_gbp_per_mwh": 3,
            },
            "financial": {
                "discount_rate": 0.08,
                "discount_rate_basis": "real",
                "price_base_year": 2030,
            },
        },
    }


@pytest.fixture
def project_path(tmp_path):
    return tmp_path / "project.json"


def write_project(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return load_project(path)


def test_gb_project_round_trip_and_independent_dated_lcoe(project_path, gb):
    project = write_project(project_path, gb)
    assert project.valuation_date == date(2030, 12, 31)
    assert project.first_operating_date == date(2030, 1, 1)
    assert project.functional_currency == "GBP"
    assert json.loads(project.to_json()) == gb
    assert write_project(project_path, json.loads(project.to_json())) == project

    case = project.to_case()
    assert case.financial.base_year == 2030
    assert case.financial.dated == gb["dates"]
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    ledger = result.annual_cashflows
    assert ledger.discount_factor.tolist() == [1.0]
    assert ledger.discounted_generation_mwh.sum() == pytest.approx(
        80, rel=1e-12, abs=1e-12
    )
    assert ledger.discounted_cost_gbp.sum() == pytest.approx(800, rel=1e-12, abs=1e-12)
    assert result.lcoe_gbp_per_mwh == pytest.approx(10, rel=1e-12, abs=1e-12)
    assert result.cost_breakdown_gbp_per_mwh["fuel_gbp"] == pytest.approx(
        6, rel=1e-12, abs=1e-12
    )

    with pytest.raises(FrozenInstanceError):
        project.entity_id = "different"
    with pytest.raises(TypeError):
        project.units["power"] = "kW"
    case.plant.capital_cost_gbp[2030] = 0
    assert project.to_case().plant.capital_cost_gbp[2030] == 240


def test_gb_project_adapter_preserves_fiscal_stub_and_valuation_date(project_path, gb):
    gb["dates"].update(year_end="03-31", valuation_date="2029-12-31")
    case = write_project(project_path, gb).to_case()
    result = calculate_lcoe(case.plant, case.scenario, case.financial)
    row = result.annual_cashflows.iloc[0]
    assert row.discount_factor == pytest.approx(
        0.9812149735824538, rel=1e-12, abs=1e-12
    )
    assert row.discounted_cost_gbp == pytest.approx(
        370.97990782021543, rel=1e-12, abs=1e-12
    )
    assert result.lcoe_gbp_per_mwh == pytest.approx(
        19.166666666666664, rel=1e-12, abs=1e-12
    )


def test_irish_project_round_trip(project_path, gb):
    del gb["annual_lcoe"]
    gb["entity"] = {
        "id": "ie-power",
        "jurisdiction": "IE",
        "functional_currency": "EUR",
    }
    gb["financing_currencies"] = ["USD"]
    gb["dates"]["first_operating_date"] = "2032-02-29"

    project = write_project(project_path, gb)
    assert project.jurisdiction == "IE"
    assert project.functional_currency == "EUR"
    assert project.reporting_currency == "GBP"
    assert project.financing_currencies == ("USD",)
    assert project.first_operating_date == date(2032, 2, 29)
    assert json.loads(project.to_json()) == gb
    assert write_project(project_path, json.loads(project.to_json())) == project
    with pytest.raises(ValueError, match="requires an annual_lcoe block"):
        project.to_case()


@pytest.mark.parametrize("version", [2, "1", 1.0, True, None])
def test_unsupported_project_versions(project_path, gb, version):
    gb["schema_version"] = version
    with pytest.raises(ValueError, match="supported integer schema_version"):
        write_project(project_path, gb)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"schema_version": 1', '"schema_version": 1, "schema_version": 1'),
        ('"id": "gb-power"', '"id": "gb-power", "id": "duplicate"'),
        ('"2030": 240', '"2030": 240, "2030": 0'),
    ],
)
def test_duplicate_project_keys(project_path, gb, old, new):
    project_path.write_text(json.dumps(gb).replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match="Repeated JSON key"):
        load_project(project_path)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("dates", "first_operating_date", "2030-02-29", "valid date"),
        ("dates", "valuation_date", "20301231", "YYYY-MM-DD"),
        ("dates", "year_end", "02-30", "valid month and day"),
        ("dates", "reporting_price_date", "2030-13", "price month"),
        ("entity", "id", " ", "nonempty"),
        ("entity", "jurisdiction", "NI", "jurisdiction"),
        ("entity", "jurisdiction", "IE", "Annual LCOE requires"),
        ("entity", "functional_currency", "EUR", "Annual LCOE requires"),
        ("units", "power", "kW_net", "unit conventions"),
        ("units", "fuel", "MWh_LHV", "unit conventions"),
    ],
)
def test_project_conventions(project_path, gb, section, key, value, message):
    gb[section][key] = value
    with pytest.raises(ValueError, match=message):
        write_project(project_path, gb)


def test_annually_labelled_period_must_contain_first_operating_date(project_path, gb):
    gb["dates"].update(year_end="03-31", first_operating_date="2030-04-01")
    with pytest.raises(ValueError, match="first operating period"):
        write_project(project_path, gb)
    gb["annual_lcoe"]["plant"]["start_year"] = 2031
    assert write_project(project_path, gb).to_case().plant.start_year == 2031


def test_unsupported_project_fields_and_annual_inputs(project_path, gb):
    gb["unexpected"] = 0
    with pytest.raises(ValueError, match="Invalid project fields"):
        write_project(project_path, gb)
    del gb["unexpected"]

    gb["reporting_currency"] = "EUR"
    with pytest.raises(ValueError, match="Annual LCOE requires"):
        write_project(project_path, gb)
    gb["reporting_currency"] = "GBP"

    gb["financing_currencies"] = ["USD", "USD"]
    with pytest.raises(ValueError, match="must be unique"):
        write_project(project_path, gb)
    gb["financing_currencies"] = ["USD"]
    with pytest.raises(ValueError, match="Annual LCOE requires"):
        write_project(project_path, gb)
    gb["financing_currencies"] = []

    finance = gb["annual_lcoe"]["financial"]
    finance["dated"] = {"valuation_date": gb["dates"]["valuation_date"]}
    with pytest.raises(ValueError, match="Invalid annual_lcoe.financial.dated fields"):
        write_project(project_path, gb)
    del finance["dated"]

    finance["base_year"] = 2030
    with pytest.raises(ValueError, match="Unsupported annual_lcoe.financial fields"):
        write_project(project_path, gb)
    del finance["base_year"]

    annual = gb["annual_lcoe"]
    annual["scenario"]["market_data_csv"] = "other.csv"
    with pytest.raises(ValueError, match="explicit market resolver"):
        write_project(project_path, gb)
    del annual["scenario"]["market_data_csv"]
    annual["plant"]["capital_cost_gbp"]["02030"] = 0
    with pytest.raises(ValueError, match="more than one value"):
        write_project(project_path, gb)
    del annual["plant"]["capital_cost_gbp"]["02030"]
    annual["plant"]["capacity_mw"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float"):
        write_project(project_path, gb)


def test_project_and_legacy_loaders_use_separate_formats(project_path, gb):
    write_project(project_path, gb)
    with pytest.raises(ValueError, match="Expected plant, scenario and financial"):
        load_case(project_path)
    with pytest.raises(ValueError, match="Expected plant, scenario and financial"):
        parse_case(project_path.read_text(encoding="utf-8"))

    legacy = gb["annual_lcoe"]
    legacy["financial"]["base_year"] = 2030
    project_path.write_text(json.dumps(legacy), encoding="utf-8")
    assert load_case(project_path) == parse_case(json.dumps(legacy))
    with pytest.raises(ValueError, match="supported integer schema_version"):
        load_project(project_path)

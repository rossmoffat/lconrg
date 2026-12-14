import json
from datetime import date
from io import StringIO

import pytest

from lconrg import (
    calendar_year,
    load_json_without_duplicates,
    load_market_profile,
    parse_case,
)


def test_in_memory_case_market_attachment_is_explicit():
    inputs = {
        "plant": {
            "capacity_mw": 1,
            "efficiency": 0.5,
            "start_year": 2030,
            "lifetime_years": 1,
        },
        "scenario": {"load_factor": 0.5, "market_data_csv": "forecast.csv"},
        "financial": {"base_year": 2030, "discount_rate": 0.08},
    }
    with pytest.raises(ValueError, match="explicit market resolver"):
        parse_case(json.dumps(inputs))

    def resolve(reference, plant):
        assert reference == "forecast.csv"
        return load_market_profile(
            StringIO(
                "year,price_basis,price_base_year,fuel_price_gbp_per_mwh\n"
                "2030,real,2025,23\n"
            ),
            start_year=plant.start_year,
            lifetime_years=plant.lifetime_years,
        )

    case = parse_case(json.dumps(inputs), resolve)
    assert case.scenario.fuel_price_gbp_per_mwh == {2030: 23}
    inputs["scenario"]["fuel_price_gbp_per_mwh"] = 20
    with pytest.raises(ValueError, match="appears in JSON and CSV"):
        parse_case(json.dumps(inputs), resolve)


def test_strict_json_and_calendar_year_helpers():
    with pytest.raises(ValueError, match="Repeated JSON key"):
        load_json_without_duplicates(b'{"outer":{"duplicate":1,"duplicate":2}}')
    assert calendar_year(date(2030, 1, 1)) == 2030
    with pytest.raises(ValueError, match="integer year or date"):
        calendar_year(True)

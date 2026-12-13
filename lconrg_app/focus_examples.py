"""Synthetic cases that exercise Studio without user files or market data."""

from dataclasses import replace

from lconrg import Case, FinancialAssumptions, PlantSpec, Scenario

from .portfolio import CaseKey, Portfolio, ScenarioId, TechnologyId

CCGT = TechnologyId("ccgt")
ENGINES = TechnologyId("engines")
WIND = TechnologyId("onshore-wind")
BASIS_CHECK = TechnologyId("other-basis")
REFERENCE = ScenarioId("reference")
GAS_SHOCK = ScenarioId("gas-shock")
TECHNOLOGIES = {
    CCGT: "CCGT",
    ENGINES: "Gas engines",
    WIND: "Onshore wind",
}
SCENARIOS = {REFERENCE: "Reference", GAS_SHOCK: "Gas shock"}
STARTING_PAIR = CaseKey(CCGT, REFERENCE)
SAMPLE_REVISION = "Example revision 01"


def example_portfolio(*, include_basis_fixture: bool = False) -> Portfolio:
    """Return a deliberately incomplete synthetic portfolio."""
    gas = {
        year: (
            28.0 - 0.4 * (year - 2030)
            if year < 2040
            else 24.0 + 0.3 * max(year - 2044, 0)
        )
        for year in range(2030, 2055)
    }
    finance = FinancialAssumptions(
        2029,
        0.08,
        inflation_rate=0.0,
        price_base_year=2029,
        price_basis="nominal",
    )
    ccgt = Case(
        PlantSpec(
            capacity_mw=700.0,
            efficiency=0.55,
            start_year=2030,
            lifetime_years=25,
            availability=0.91,
            capital_cost_gbp={2028: 200e6, 2029: 280e6},
            fixed_opex_gbp=12e6,
            variable_opex_gbp_per_mwh=0.5,
            fuel_carbon_intensity_t_per_mwh=0.185,
        ),
        Scenario(0.60, gas, 65.0),
        finance,
    )
    engines = Case(
        replace(
            ccgt.plant,
            capacity_mw=200.0,
            efficiency=0.43,
            availability=0.93,
            capital_cost_gbp={2028: 60e6, 2029: 90e6},
            fixed_opex_gbp=5e6,
        ),
        replace(ccgt.scenario, load_factor=0.42),
        replace(finance, discount_rate=0.09),
    )
    wind = Case(
        replace(
            ccgt.plant,
            capacity_mw=150.0,
            efficiency=1.0,
            availability=0.97,
            capital_cost_gbp={2028: 70e6, 2029: 110e6},
            fixed_opex_gbp=4.5e6,
            fuel_carbon_intensity_t_per_mwh=0.0,
        ),
        Scenario(0.34),
        finance,
    )
    return Portfolio(
        {
            STARTING_PAIR: ccgt,
            CaseKey(ENGINES, REFERENCE): engines,
            CaseKey(WIND, REFERENCE): wind,
            **(
                {
                    CaseKey(BASIS_CHECK, REFERENCE): replace(
                        ccgt,
                        financial=replace(
                            finance, inflation_rate=None, price_base_year=None
                        ),
                    )
                }
                if include_basis_fixture
                else {}
            ),
            CaseKey(CCGT, GAS_SHOCK): replace(
                ccgt,
                scenario=replace(
                    ccgt.scenario,
                    fuel_price_gbp_per_mwh={
                        year: price * 1.25 for year, price in gas.items()
                    },
                ),
            ),
            CaseKey(ENGINES, GAS_SHOCK): replace(
                engines, scenario=replace(engines.scenario, load_factor=0.0)
            ),
        }
    )

"""Small synthetic inputs for the Studio replay and portfolio tests."""

from lconrg import Case, FinancialAssumptions, PlantSpec, Scenario


def synthetic_ccgt(*, gas_multiplier: float = 1.0, load_factor: float = 0.60) -> Case:
    """Build the public Studio demo case without market files or external data."""
    gas_profile = dict.fromkeys(range(2040, 2045), 24.0)
    gas_profile.update({year: 28.0 - 0.4 * (year - 2030) for year in range(2030, 2040)})
    gas_profile.update({year: 24.0 + 0.3 * (year - 2044) for year in range(2045, 2055)})
    return Case(
        plant=PlantSpec(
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
        scenario=Scenario(
            load_factor=load_factor,
            fuel_price_gbp_per_mwh={
                year: price * gas_multiplier for year, price in gas_profile.items()
            },
            carbon_price_gbp_per_tonne=65.0,
        ),
        financial=FinancialAssumptions(
            base_year=2029,
            discount_rate=0.08,
            inflation_rate=0.0,
            price_base_year=2029,
            price_basis="nominal",
        ),
    )

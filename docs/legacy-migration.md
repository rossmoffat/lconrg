# Migrating from the legacy `Plant` API

The deprecated `lconrg.lconrg.Plant` Python API was removed by pull request #132. Use
`PlantSpec`, `Scenario`, and `FinancialAssumptions` with `calculate_lcoe` for
programmatic calculations, or load a JSON case with `load_case`.

Legacy calculations that used `Plant` methods for intermediate profiles should
move to explicit scenario inputs and inspect `LCOEResult.annual_cashflows` for
annual results. In particular, map capital schedules to `capital_cost_gbp`,
fixed costs to `fixed_opex_gbp`, and operating assumptions to `Scenario` fields.
The case file in `tests/fixtures/pricing/legacy-minimal.json` demonstrates
a two-year annual case and is guarded by frozen ledger assertions in
`tests/test_financial_invariants.py`.

The replacement API also exposes pricing metadata and optional dated finance;
these are opt-in case inputs. Existing annual cases can continue to use integer
year schedules and `financial.base_year`/`inflation_rate` assumptions.

Convert kGBP schedules to GBP by multiplying each value by 1,000. Limit
operating profiles to the plant lifetime. The hourly O&M alias is still
accepted, and an explicit per-MWh amount takes precedence.

```python
from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe

plant = PlantSpec(1, 0.5, 2030, 1, capital_cost_gbp={2030: 2 * 1000})
operations = Scenario(0.5, fuel_price_gbp_per_mwh=20, hours_in_year=100)
result = calculate_lcoe(plant, operations, FinancialAssumptions(2030, 0.08))
assert result.lcoe_gbp_per_mwh == 80
assert result.annual_cashflows.loc[2030, "generation_mwh"] == 50
```

Use the ledger's `discount_factor` column in place of the old
`present_value_factor` helper. Construction and retirement rows may
extend beyond the years in the operating profiles.

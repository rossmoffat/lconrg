# 2030 UK generation portfolio

Purchase, trading, and investment decisions should not rely on these
illustrative inputs. They are a reconstruction using public information
from [DESNZ Electricity Generation Costs 2025][report], **not the department's
full internal model or published LCOE outputs**. Every data file here is a
native LCONRG input.

## Upload and compare

- In Studio, open **Try Focus preview → Import portfolio**. Upload the seven
  `*__2030-central.json` files and `gas-and-traded-carbon-2024-gbp.csv`.
  In the import form, bind that CSV to each **gas** case and mark those cases
  for gas edits. Leave wind and solar unbound. Stage, select, and load.
- Include the `low-load` and `high-load` JSONs to compare all 15 cases in
  Matrix. They vary **gas utilisation**, not gas price or capex. Renewables
  have their own single central net load; a renewable at a gas peaking or
  baseload regime is not defined. All cases use 2030 commissioning and
  real 2024 GBP. LCOE is generation cost, not a measure of capacity value
  or dispatchability.
- CLI and Python resolve the adjacent market CSV automatically:

```console
uv run --locked lconrg run samples/desnz/2025/2030-portfolio/gas-ccgt__2030-central.json --compare samples/desnz/2025/2030-portfolio/gas-reciprocating-engine__2030-central.json
```

```python
from lconrg import calculate_lcoe, load_case

case = load_case("samples/desnz/2025/2030-portfolio/gas-ccgt__2030-central.json")
result = calculate_lcoe(case.plant, case.scenario, case.financial)
print(result.lcoe_gbp_per_mwh)
```

## Source mapping

All plant inputs start from the [Annex A workbook][annex], sheet
`Technical and Cost Assumptions`. The entries below are worksheet column
letters; the source's dispatch labels (5%, 30%, 93%) are not the net load
fractions actually used in generation.

| Plant | Low / central / high columns | Net load factors |
| --- | --- | --- |
| Large-scale solar | — / D / — | 12% first year |
| Onshore wind | — / I / — | 36% |
| Fixed offshore wind | — / N / — | 48%, resolving footnote 11 |
| CCGT | X / AC / AH | 5% / 28% / 86% |
| OCGT 300 MW class | AM / AR / AW | 5% / 29% / 88% |
| OCGT 760 MW class | BB / BG / BL | 5% / 29% / 88% |
| Gas reciprocating engine | BQ / BV / CA | 5% / 29% / 88% |

- Rows 2–6 supply commissioning, capacity, load, efficiency and life. Model
  availability as 1 because **the published load factor already includes
  availability**. Output uses 8,760 hours. For the renewables, unit efficiency
  is a structural placeholder with no fuel cost. Solar uses 0.3% annual
  degradation after the first year, from [Arup §6.4.2][solar].
- Use medium pre-development, construction and infrastructure costs and
  durations (rows 8, 11, 20, 23 and 32). Convert £/kW to £ using MW × 1,000;
  infrastructure is total £000s and is phased with construction. Offshore
  infrastructure is excluded from capex as specified in the Annex A Home
  notes; do not add a second connection charge. Date development and build
  backwards from COD. Rows 13–18 and 25–30 provide weights. Spread any
  Year 6+ development share evenly over remaining development years and
  normalise rounded weights to sum to one. Solar retains both published
  80/20 payments in 2029 and 2030 despite the rounded one-year duration.
- Rows 34, 36 and 37 are annual fixed O&M, insurance and system charges per
  MW; preserve the **negative network charge** for reciprocating engines.
  Row 35 is variable cost per MWh, row 39 the real hurdle rate, row 43
  the medium decommissioning cost per MW, booked in the first non-operating
  year where available. Gas has no decommissioning entry in Annex A.
  Discounting uses 2024 as a common reference year. No separate learning
  multiplier or inflation escalation is applied to these published inputs.

### Shared gas and carbon profile

- Use central gas from the **Gas** sheet, column D (series **B**) of the
  [2025 fossil fuel price workbook][gas]. Convert real 2024 p/therm to
  GBP/MWh of fuel by dividing by 100 and then 0.029307107 MWh/therm.
  Interpret the rounded Annex A gas efficiencies as gross/HHV, consistent
  with the gross fuel conversion and their relationship to the higher
  LHV efficiencies in the [CEPA/GHD technology study][unabated]. Use
  0.183 tCO₂/MWh on the gross basis from [DUKES 2025][dukes].
- Use the **Net Zero Strategy Aligned** column of the [2025 traded carbon
  values, Table 1][carbon]. Convert real 2025 prices to 2024 using the
  2024/2025 calendar-year GDP deflator ratio of **0.964342** from the
  [March 2026 Quarterly National Accounts update][deflator]. This is a
  **traded-carbon-only** scenario: the main DESNZ report also includes
  Carbon Price Support. No unverified long-run CPS policy is assumed here.
- Both series end in 2050. Hold the last published values flat in real
  terms through the final gas operating year (2054). This is a sample
  convention, not a DESNZ projection.

Example outputs are **£60.20/MWh solar**, **£103.16/MWh fixed offshore
wind**, and **£141.20/MWh central CCGT**, all real 2024 GBP. Solar and fixed
offshore round to the published 2030 totals (£60 and £103); central CCGT
does not reproduce the Annex A £147. We do not calibrate the input prices
or engine to those totals. Hydrogen and gas CCUS are omitted until a
defensible physical and price basis can be sourced. No figures were
back-solved from published LCOEs.

[report]: https://www.gov.uk/government/publications/electricity-generation-costs-2025
[annex]: https://assets.publishing.service.gov.uk/media/69d8efec96c86b7513170229/annex-a-additional-estimates-and-key-assumptions-2025.xlsx
[solar]: https://assets.publishing.service.gov.uk/media/68ba91f411b4ded2da19fe92/onshore-wind-and-solar-pv-cost-electricity-report-update-2024.pdf
[gas]: https://www.gov.uk/government/publications/fossil-fuel-price-assumptions-2025
[unabated]: https://www.gov.uk/government/publications/unabated-gas-cost-and-technical-assumptions
[dukes]: https://assets.publishing.service.gov.uk/media/68dbe486dadf7616351e4c4b/DUKES_2025_Annexes_A-J.pdf#page=12
[carbon]: https://www.gov.uk/government/publications/traded-carbon-values-used-for-modelling-purposes-2025/traded-carbon-values-used-for-modelling-purposes-2025
[deflator]: https://www.gov.uk/government/statistics/gdp-deflators-at-market-prices-and-money-gdp-march-2026-quarterly-national-accounts

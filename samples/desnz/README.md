# UK electricity generation cost samples

These are offline, editable LCONRG inputs drawn from three editions of the
[GOV.UK electricity generation costs series](https://www.gov.uk/government/collections/energy-generation-cost-projections).
They are examples, not current forecasts, recommended investment assumptions,
or a complete copy of the government datasets.

| Edition | Money basis | Examples | What is verified |
| --- | --- | --- | --- |
| [DESNZ 2025](https://www.gov.uk/government/publications/electricity-generation-costs-2025) | Real 2024 GBP | 2030 H-class CCGT and onshore wind | Annex B CCGT replay; wind difference reconciled |
| [DESNZ 2023](https://www.gov.uk/government/publications/electricity-generation-costs-2023) | Real 2021 GBP | 2025 H-class CCGT and offshore wind | Annex B calculator replay |
| [BEIS 2020](https://www.gov.uk/government/publications/beis-electricity-generation-costs-2020) | Real 2018 GBP | 2025 onshore wind, offshore wind and large-scale solar; low, medium and high costs | LCONRG examples based on the assumptions workbook, not report reproductions |

**Compare within an edition first.** No inflation rebasing is applied; different
editions also reflect different commissioning dates, technology definitions and
assumptions. Even within one edition, these workbook projects are illustrative
rather than matched alternatives delivering an identical power service.

## Start here

From the repository root:

```console
uv run --locked lconrg run samples/desnz/2025/ccgt_h_class__2025_medium.json --compare samples/desnz/2025/onshore_wind__2025_medium.json
uv run --locked lconrg run samples/desnz/2025/ccgt_h_class__2025_medium_csv.json --csv /tmp/ccgt-2025-ledger.csv
```

Or use the public Python API:

```python
from pathlib import Path

from lconrg import (
    Case, FinancialAssumptions, LCOEResult, MarketProfile, PlantSpec, Scenario,
    calculate_lcoe, load_case, load_market_profile,
)

folder = Path("samples/desnz/2025")
case: Case = load_case(folder / "ccgt_h_class__2025_medium.json")
plant: PlantSpec = case.plant
scenario: Scenario = case.scenario
financial: FinancialAssumptions = case.financial
market: MarketProfile = load_market_profile(
    folder / "ccgt-market.csv",
    start_year=plant.start_year,
    lifetime_years=plant.lifetime_years,
)
scenario, financial = market.apply(scenario, financial)
result: LCOEResult = calculate_lcoe(plant, scenario, financial)
print(result.lcoe_gbp_per_mwh)
print(result.cost_breakdown_gbp_per_mwh)
print(result.annual_cashflows)
print(result.annual_lcoe_gbp_per_mwh.dropna())
print(result.annualised_fixed_cost_gbp_per_kw_year)
```

In Streamlit, choose **Try Focus preview → Import portfolio**. Upload the two
2025 standalone case JSONs for a two-technology comparison, or the nine 2020
case JSONs for a three-technology × three-scenario grid. To try a separate
forecast, substitute the `_csv.json` variant of the CCGT case, upload that
edition's `ccgt-market.csv` and bind it explicitly. Don't load both variants
of a case as separate assumptions. No app defaults are changed.

## File formats and provenance

- Each standalone JSON is a native `Case`: `plant`, `scenario`, `financial`.
  Filenames use Studio's `technology__scenario.json` convention.
- The two CCGT market CSVs are native `MarketProfile` inputs. The adjacent
  `_csv.json` files reference them instead of embedding the same prices.
- [case-inputs.csv](case-inputs.csv) is the full standalone JSON input set in
  long form for Excel or data tools (not a market-profile upload). Group by
  `case`, `section`, `field`; an empty `year` is a scalar, otherwise it's
  a dated entry. Decode `value_json` as JSON to retain numeric/string types.
- [catalog.json](catalog.json) records case paths, price years, commissioning
  years, workbook links, SHA-256 fingerprints, source cells and (where
  available) cached Annex B results. Blank benchmarks are not zeros.

## Source mappings and limits

**2023/2025 Annex B.** Spreadsheet years and illustrative parameters are kept
as published. The project start (D5) is the discount base; operating years are
D7 through D8 minus one. Capacity, efficiency, hurdle rate and hours are
D11:D14; year headers are row 20, gross load and availability rows 25–26,
annual capital rows 36 + 45 (× £1m), total fixed O&M row 55 (× £1m, includes
insurance and system charges), and effective variable O&M row 60 (× £1m)
divided by row 27 generation. For CCGT, divide row 64 by the workbook D15
MWh/therm and row 79 by 1,000 and D15; carbon price is row 77. The pairing
with the workbook's **LHV-labelled efficiency** is an arithmetic replay,
not a recommendation to combine gross and net calorific inputs in a new
model. The example carbon prices are not DESNZ's internal report forecasts
or a forecast of UK ETS cash prices. For known differences from report
tables, see [external validation](../../docs/studio-desnz-validation.md).

The 2025 wind case deliberately retains fixed O&M for every operating year.
Annex B sums fixed O&M through 2061 (F56 ends at AW56) but counts generation
through 2064. The omitted 2062–64 fixed O&M rows (AX56:AZ56) total £265,666.60
discounted; this explains the difference between the workbook's £57.97/MWh
and LCONRG's £58.23/MWh, both in real 2024 GBP. Three other Annex B cases
reproduce their saved workbook results without adjustment.

**2020 BEIS assumptions.** The 2025 columns CB (onshore), CF (offshore),
and CJ (solar) use net load factor directly with availability 1 so outages
aren't applied twice. Pre-development and construction use each band's
£/kW rates and the published phased shares; infrastructure is spread on the
construction profile. For solar, zero construction years plus 100% first
period phasing means build expenditure is booked at COD. Fixed O&M, insurance
and network charges are added and multiplied by MW. The hours convention
(8,760), unit efficiency for non-fuel assets and this spend timing are LCONRG
modelling conventions; don't infer parity with published BEIS LCOEs. Only
pre-development and construction costs vary across these three bands.

No non-zero capture, storage, major maintenance, decommissioning or residual
values are fabricated for these samples. They do not exercise every optional
model input; refer to the existing API tests for those mechanics.

Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
Sources: Department for Energy Security and Net Zero (2023, 2025) and
Department for Business, Energy & Industrial Strategy (2020), UK Crown copyright.

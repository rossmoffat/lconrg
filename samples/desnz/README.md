# UK electricity generation cost samples

These are offline, editable LCONRG inputs drawn from three editions of the
[GOV.UK electricity generation costs series](https://www.gov.uk/government/collections/energy-generation-cost-projections).
This pack contains only runnable case inputs, not current forecasts or
recommended investment assumptions.

| Edition | Money basis | Runnable examples | What is verified |
| --- | --- | --- | --- |
| [DESNZ 2025](https://www.gov.uk/government/publications/electricity-generation-costs-2025) | Real 2024 GBP | 2030 H-class CCGT and onshore wind | Annex B CCGT replay; wind difference reconciled |
| [DESNZ 2023](https://www.gov.uk/government/publications/electricity-generation-costs-2023) | Real 2021 GBP | 2025 H-class CCGT and offshore wind | Annex B calculator replay |
| [BEIS 2020](https://www.gov.uk/government/publications/beis-electricity-generation-costs-2020) | Real 2018 GBP | 2025 onshore wind, offshore wind and large-scale solar; low, medium and high costs | LCONRG examples based on the assumptions workbook, not report reproductions |

**Compare within an edition first.** No inflation rebasing is applied; different
editions also reflect different commissioning dates, technology definitions and
assumptions. Even within one edition, these workbook projects are illustrative
rather than matched alternatives delivering an identical power service.

## Start with the 2030 portfolio

The [DESNZ 2025 portfolio](2025/2030-portfolio/README.md) is the main sample
set: **15 runnable cases across seven technologies**. It includes solar,
onshore and fixed offshore wind, CCGT, two OCGT sizes and reciprocating
engines. All commission in 2030 and use real 2024 GBP. The gas cases share
one forecast CSV. They are rebuilds from public inputs, not replicas of
the department's generation-cost model.

For Studio, upload the seven `*__2030-central.json` files and the shared
market CSV from the portfolio folder. Explicitly bind the CSV to the four
gas cases before staging. The same case files can be run unchanged from the
CLI or via Python, where the adjacent CSV is found automatically.

## Other editions and workbook checks

1. Open **Try Focus preview → Import portfolio**.
2. Upload the top-level JSON files from **one edition folder**. All are
   self-contained. Use the nine 2020 files to explore three cost bands in Matrix. For the 2025
   calculator checks, select both JSONs inside `2025/annex-b/`.
3. Choose **Stage import**, select the ready cases, then **Load selected cases**.

For a separate market forecast, use the JSON **and** CSV in that edition's
`market-csv-example/` folder instead of its standalone CCGT JSON. In Studio,
bind the uploaded CSV explicitly to the CCGT case before staging. Those two
files calculate the same case as the standalone JSON; don't load both variants.

## Run the Annex B checks

From the repository root:

```console
uv run --locked lconrg run samples/desnz/2025/annex-b/ccgt_h_class__2025_medium.json --compare samples/desnz/2025/annex-b/onshore_wind__2025_medium.json
uv run --locked lconrg run samples/desnz/2025/annex-b/market-csv-example/ccgt_h_class__2025_medium.json --csv /tmp/ccgt-2025-ledger.csv
```

Or use the public Python API:

```python
from pathlib import Path

from lconrg import (
    Case,
    FinancialAssumptions,
    LCOEResult,
    MarketProfile,
    PlantSpec,
    Scenario,
    calculate_lcoe,
    load_case,
    load_market_profile,
)

folder = Path("samples/desnz/2025/annex-b")
case: Case = load_case(folder / "ccgt_h_class__2025_medium.json")
plant: PlantSpec = case.plant
scenario: Scenario = case.scenario
financial: FinancialAssumptions = case.financial
market: MarketProfile = load_market_profile(
    folder / "market-csv-example" / "ccgt-market.csv",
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

## Source workbooks

- [2025 Annex B calculator](https://assets.publishing.service.gov.uk/media/6a07221011067c8a15431e0a/Annex_B_-_Example_LCOE_calculator_2025.xlsx):
  `CCGT LCOE` and `Onshore Wind LCOE`.
- [2023 Annex B calculator](https://assets.publishing.service.gov.uk/media/64f19bbf9ee0f2000fb7bd53/Annex_B_-_Example_LCOE_calculator_correction_20230831.xlsx):
  `CCGT LCOE calc` and `Offshore LCOE`.
- [2020 key assumptions](https://assets.publishing.service.gov.uk/media/5f450d378fa8f55de885e1b8/GC20_Key_Data_and_Assumptions.xlsx):
  `Technical and cost assumptions`, columns CB, CF and CJ.

Published benchmark tables and incomplete assumptions are intentionally not
included as sample data: they can't calculate a standalone case in Studio.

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
tables, see [external validation](../../apps/studio/docs/studio-desnz-validation.md).

The 2025 Annex B wind case deliberately retains fixed O&M for every operating year.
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

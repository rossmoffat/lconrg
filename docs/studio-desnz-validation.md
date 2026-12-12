# Studio external validation: DESNZ CCGT

This is a cross-check of the public illustrative calculator, not a calibration
of LCONRG or a claim to reproduce the report's Table 4.

## Annex B: illustrative case reproduced

Using the Annex B workbook linked by
[DESNZ Electricity Generation Costs 2025](https://www.gov.uk/government/publications/electricity-generation-costs-2025),
an independent LCONRG replay matched the cached `CCGT LCOE!D17` result at
**£132.9001931971/MWh in real 2024 GBP**. Discounted quantities matched separately:
28,669,851.416218 MWh of net generation (`F28`) and £3,810,228,792.14719 of
cost (sum of `F37,F46,F56,F61,F68,F74,F83,F88` × £1 million).

| Component | Replayed £/MWh |
| --- | ---: |
| Development and construction | 46.091765 |
| Fixed O&M, insurance and system charges | 9.367589 |
| Variable O&M | 4.554491 |
| Fuel | 39.773815 |
| Carbon | 33.112533 |

To reproduce, take cached values from the CCGT sheet. Use 1,666 MW (`D11`),
8.9% real (`D13`), 8,760 hours (`D14`), a start-of-2025 discount base (`D5`),
and 2030–2054 operation (`M:AK`). Take operating load and availability from
rows 25–26 (30% × 93% = 27.9% net); development and construction in rows 36
and 45; fixed O&M in row 55; variable O&M in row 59. Convert £ million to £
where applicable. Use the inputs as already-real 2024 amounts without adding
inflation. For an *arithmetic replay* use `D12=0.60227838`, the workbook's
labelled LHV efficiency; divide row 64's £/therm by `D15=0.0293` MWh/therm
for effective fuel price, and divide row 79's kgCO₂/therm by 1,000 and `D15`
for effective emissions intensity. Row 77 supplies £/tCO₂. This matches the
workbook's combination of a gross-labelled therm conversion and labelled LHV
efficiency. It is not a physical HHV assumption: physical substitution must
transform efficiency, fuel price and emissions factor consistently.

## Table 4: not reconciled

[Report Table 4](https://assets.publishing.service.gov.uk/media/69ba657326909a14239612e3/electricity-generation-costs-report-2025.pdf#page=25)
reports £109/MWh with updated carbon assumptions versus £165/MWh with older
ones, both real 2024 GBP, for a 2030 CCGT labelled 93% load. The currently
linked Annex A instead shows £111/MWh at `Additional Estimates 2030!I15`
and 86% net load at `Technical and Cost Assumptions!AH4`. Changing only
illustrative Annex B gross load to 93% yields £95.330953/MWh, not Table 4.
Annex B explicitly uses illustrative assumptions without the internal annual
carbon input series. This is not enough evidence to attribute the £111 versus
£109 difference or to claim parity for either reported scenario. Do not turn
the report numbers into a regression test or tune the engine to produce them
without sourced yearly inputs and a reconciliation of timing and price basis.

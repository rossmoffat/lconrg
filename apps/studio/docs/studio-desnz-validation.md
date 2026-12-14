# Studio external validation: DESNZ CCGT

This note distinguishes an exact replay of DESNZ's illustrative Annex B
calculator from the published Annex A estimates and Table 4. The checked-in
2030 portfolio uses public inputs; it is not calibrated to either set of
headline estimates.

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

## Annex A: the current 2030 sample and its residuals

Run the CCGT cases in the [2030 sample portfolio](../../../samples/desnz/2025/2030-portfolio/README.md)
with their adjacent market CSV. The comparator is the [published Annex A
workbook](https://assets.publishing.service.gov.uk/media/69d8efec96c86b7513170229/annex-a-additional-estimates-and-key-assumptions-2025.xlsx),
`Additional Estimates 2030!G15:I15`. Residual is LCONRG minus the displayed
Annex A total. All prices are real 2024 GBP. PV measures are **LCONRG only**:
Annex A does not publish the corresponding separate PV cost and output.

| Gross load label | Published net load | LCONRG PV cost (£bn) | LCONRG PV net generation (TWh) | LCONRG (£/MWh) | Annex A (£/MWh) | Residual (£/MWh) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 5% | 1.894710 | 4.718059 | 401.59 | 424 | −22.41 |
| 30% | 28% | 3.730766 | 26.421130 | 141.20 | 147 | −5.80 |
| 93% | 86% | 8.360820 | 81.150614 | 103.03 | 111 | −7.97 |

The Annex A technical columns `X`, `AC` and `AH` show these net loads
(row 4), a 1,666 MW plant, 54% efficiency, 25-year life and 8.9% real
hurdle rate. The cases apply the rounded net percentages once: do not
multiply them by 93% availability again. Annual net generation in the
current high-load sample is 12,550,977.6 MWh. This sample discounts from
the start of 2024; Annex B discounts from the start of 2025. Changing
only the discount base multiplies both PVs by the same factor and
cannot explain an LCOE residual.

| High-load component | LCONRG (£/MWh) | Annex A display, `I5:I10` (£/MWh) |
| --- | ---: | ---: |
| Development and construction | 15.39 | <1 and 15, respectively |
| Fixed O&M including insurance and network charges | 3.04 | 3 |
| Variable O&M | 5.00 | 5 |
| Fuel | 43.08 | 45 |
| Carbon | 36.52 | 41 |

Annex A reports rounded components, so comparing those components cannot
produce an exact decomposition of the residual. The largest visible gap
at low load is capital and fixed O&M per MWh (LCONRG £264.70 and £52.28
versus Annex A £271 construction, £6 development and £56 fixed O&M).
Exact low-load availability, net generation, spend timing, and unrounded
inputs would be necessary to separate those differences.

### A carbon sensitivity, not a match

The repository sample uses [published traded carbon][traded] on a 2024
price basis, no Carbon Price Support (CPS), and a flat real carry-forward
after 2050. The 2025 report says it included ETS and CPS; it does not
provide a complete pair of annual carbon input paths for Table 4. An
*illustrative* constant real £18/tCO₂ adder would increase the sample
by exactly £6.10/MWh (`18 × 0.183 / 0.54`): the low, central and
high totals would be £407.69, £147.30 and £109.13. That last result rounds
to Table 4's £109 but is not an independent reproduction. In particular,
the high case would still have lower fuel (£43.08 vs £45) and higher
carbon (£42.62 vs £41) than Annex A shows. The adder is a sensitivity to
the [historical CPS rate][cps], not a verified 2030–2054 policy or forecast.

## Table 4: not reconciled

[Report Table 4](https://assets.publishing.service.gov.uk/media/69ba657326909a14239612e3/electricity-generation-costs-report-2025.pdf#page=25)
reports £109/MWh with updated carbon assumptions versus £165/MWh with
older ones for the **2025 plant vintage**, both real 2024 GBP and for a
2030 commissioning/93%-labelled case. The **2023 vintage** in the same
table is £107/£163 under the respective same carbon assumptions; it is
not an alternate path for the 2025 sample. The £56/MWh difference within
each vintage is a reported result, not an input and not a reason to
reverse-engineer or backfill an annual carbon curve. The Table 4 £109
differs by £2 from the corresponding currently linked Annex A display.
Independently replacing only illustrative Annex B gross load with 93%
yields £95.330953/MWh, not Table 4; the example uses a different cashflow
and fuel/carbon basis from the sourced portfolio and explicitly does not
use the department's internal carbon price series.

To reconcile Table 4, obtain the exact annual gas, emissions pricing
(including CPS and the older appraisal convergence), net generation,
phased costs, and price/discount conventions for both runs, plus a
published explanation of the Annex A/Table 4 difference. Compare
discounted cost and net MWh, then unrounded components and finally LCOE.
Do not use Table 4 as a regression test or tune existing engine outputs
to match its rounded figures.

Re-run the repository checks from the repository root:

```console
uv run --locked --group app pytest -q \
  apps/studio/studio_tests/test_desnz_samples.py \
  apps/studio/studio_tests/test_desnz_2030_portfolio.py
```

[traded]: https://www.gov.uk/government/publications/traded-carbon-values-used-for-modelling-purposes-2025/traded-carbon-values-used-for-modelling-purposes-2025
[cps]: https://www.gov.uk/government/publications/budget-2025-overview-of-tax-legislation-and-rates-ootlar/annex-a-rates-and-allowances

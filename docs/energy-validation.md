# Independent energy and contract references

[#187](https://github.com/rossmoffat/lconrg/issues/187) checks annual LCOE,
dated repricing, interval power settlement, storage dispatch and the
synthetic analyst review. The calculation code is from master
`d78368422a0b38dde5ec7f778d1182d7e1277189`, package `lconrg-uk 2026.12.22.1`.
The isolated wheel ran under CPython 3.12.14, NumPy 2.5.5, pandas 3.1.2 and
SciPy 1.18.1. GPT-6.3 Astra high independently derived the references from
the inputs before comparing the installed calculation. Expected and
observed values below agree to the precision shown unless a comparator
difference is stated.

## Reproduce on the installed wheel

From the checkout, build the wheel and install it with the locked dispatch
dependencies. Run from a separate, writable working directory.

```bash
repo="$(pwd)"
work="$(mktemp -d)"
uv build --wheel --out-dir "$work/wheels"
uv export --locked --no-dev --no-emit-workspace --extra dispatch \
    --format requirements-txt --output-file "$work/runtime.txt"
uv venv --python 3.12.14 "$work/env"
uv pip sync --python "$work/env/bin/python" --require-hashes "$work/runtime.txt"
uv pip install --python "$work/env/bin/python" --no-deps "$work"/wheels/*.whl
mkdir "$work/results"
cp -R "$repo/samples/review" "$repo/samples/split-case" "$work/"
cd "$work/results"
"$work/env/bin/python" -I "$repo/docs/examples/validation/energy_reference.py" "$repo"
"$work/env/bin/lconrg" review "$work/review/plants.review.json" > preview.json
"$work/env/bin/lconrg" review "$work/review/plants.review.json" \
    --execute --snapshot snapshot.json > execution.json
"$work/env/bin/python" -I "$repo/docs/examples/validation/review_reference.py" execution.json
mv "$work/review" "$work/split-case" "$work/results/"
"$work/env/bin/lconrg" review snapshot.json --replay > replayed.json
cmp execution.json replayed.json
```

The energy reference exercises `load_case`, `calculate_lcoe`,
`lconrg run` with the CPI audit CSV, `settle_power_contracts`,
`settle_metered_intervals`, `lconrg settle-power`, and the public
Python dispatch and hybrid settlement functions. The analyst
[Python and CLI walkthrough](analyst-guide.rst#analyst-review-preview)
also exercises `preview_review`, `capture_review`, `execute_review` and
`replay_review`. Preview, execution and snapshot matched between Python
and the CLI. Both paths replayed identically after moving the inputs.

## DESNZ 2025

Use real 2024 GBP per net MWh throughout. The transcriptions are the
[Annex B inputs](../samples/desnz/2025/annex-b) and the
[Annex A-derived 2030 portfolio](../samples/desnz/2025/2030-portfolio).
The government publication links Annex A as updated on 18 March 2026
and the illustrative Annex B calculator. Direct access to the two XLSX
files returned HTTP 403 in the validation environment. The fresh
calculations use checked-in inputs and the existing workbook cell mapping
and cached results. The public report was inspected independently.
[DESNZ publication][desnz] · [Annex A][annex-a] · [Annex B][annex-b] ·
[Repository workbook mapping](../samples/desnz/README.md)

Calculate annual generation as MW × hours × net load. Discount generation
and each cost stream by `(1 + r)^(base year − year)`. Capital is the phased
development and construction schedule. Apply fixed O&M including insurance and
network charges each operating year. Variable O&M uses net MWh. Gas
consumption is net MWh divided by efficiency. Apply gas price to fuel MWh
and carbon price to fuel MWh times tonnes per fuel MWh. Divide summed
discounted costs by summed discounted generation. The reference uses
Decimal arithmetic directly on the JSON and CSV inputs.

| Case and timing | Net MWh/year | Discounted net MWh | Discounted cost, £ | Reference and wheel, £/net MWh | External comparator, £/net MWh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Annex B H-class CCGT, 2025 base, 2030–54, 8.9% | 4,071,770.64 | 28,669,851.416218 | 3,810,228,792.147187 | 132.900193197088 | 132.9001931971 cached |
| Annex B onshore wind, 2020 base, 2030–64, 7.6% | 164,533.824 | 1,033,537.412755 | 60,180,122.902668 | 58.227328938414 | 57.97 cached |
| Annex A-derived central CCGT, 2024 base, 2030–54, 8.9% | 4,086,364.8 | 26,421,130.156373 | 3,730,765,763.996630 | 141.203867583109 | 147 displayed |
| Annex A-derived high-load CCGT, same dates and hurdle | 12,550,977.6 | 81,150,614.051718 | 8,360,819,987.565183 | 103.028425419390 | 111 displayed, 109 in report Table 4 |

For Annex B CCGT, 1,666 MW × 8,760 h × 30% gross load × 93% availability
gives 27.9% net load. The workbook pairs its labelled LHV efficiency
0.60227838 with a 0.0293 MWh/therm conversion. This follows the published
calculator arithmetic. For physical HHV modelling, the fuel, efficiency
and emissions factors require a consistent basis. Capital, fixed O&M,
variable O&M, fuel and carbon contribute £46.091765, £9.367589, £4.554491,
£39.773815 and £33.112533 per net MWh. The discounted quantities reconcile
to cached `CCGT LCOE!F28` and the summed cost lines behind `D17`.

For Annex B wind, 51.6 MW × 8,760 h × 36.4% gives the annual generation
above. The prior cell inspection found that `F56` stops fixed O&M in
2061 while generation extends through 2064. Removing the three final
fixed-cost payments reduces discounted cost by £265,666.603871 and gives
£57.970282990592 per net MWh. The model includes those operating costs.

The Annex A technical assumptions in columns AC and AH use the same
1,666 MW and commissioning year with 28% and 86% net loads and 54% gross
efficiency. Net loads already include availability. The central ratios
for capital, fixed O&M, variable O&M, gas and carbon are £47.268697,
£9.336269, £5.000000, £43.076422 and £36.522480 per net MWh. Higher
utilisation dilutes the first two to £15.389808 and £3.039715. The other
ratios stay constant under identical annual market and cost paths.
A common one-year shift of discount origin scales cost and generation
PV equally and leaves LCOE unchanged. The round-number Annex A totals
come from the earlier workbook transcription, `Additional Estimates
2030!H15:I15`. The respective residuals are −£5.796132 and −£7.971575
per net MWh. The high-load residual to the independently inspected
report Table 4 is −£5.971575 per net MWh.

The sample uses public central gas, traded carbon repriced by the
0.964342 GDP deflator ratio, and real flat carry-forward after 2050. The
report includes Carbon Price Support. The high-load Annex A displays
fuel at £45 and carbon at £41 per MWh against the sample's £43.08 and
£36.52. This locates most of the visible gap within the fuel and carbon
scope. The department's unrounded generation and dated cost paths are
unavailable, and the £2 difference between the high-load workbook
display and report Table 4 remains unverified. No assumption is
back-solved to match the £147, £111 or £109 totals. [DESNZ report, Table 4][table-4]

## Dated CPI

Freeze ONS D7BT all-items CPI (2015 = 100), release 16 December 2026.
The runnable inputs retain every month from July to November, including
August 143.6 and September 144.1. A £1,000 real capital payment becomes
nominal cash by multiplying by destination-month CPI divided by source-month
CPI. Check the ledger's cash before discounting and the audit's actual
source, applied ratio and vintage. The forecast is flat for the fixture's
later operating year. [ONS series D7BT][ons]

| Source and payment month | Input and destination CPI | Reference and wheel, £ before discount |
| --- | --- | ---: |
| July to October 2026 | 142.9 to 144.9 | 1,013.995801259622 |
| July to November 2026 | 142.9 to 144.5 | 1,011.196641007698 |
| November to July 2026 | 144.5 to 142.9 | 988.927335640138 |
| October to November 2026 | 144.9 to 144.5 | 997.239475500345 |

November's lower observation reduces the otherwise identical July-base
payment by £2.799160251924. A monotonic interpolation or an uplift
applied in both directions would fail these controls.

## GB wind CfD and Irish merchant wind

The GB control uses Part 5B of DESNZ AR6 Standard Terms and Conditions
v6, 13 March 2024, for an intermittent award with that part applied.
Definitions in Condition 17 cap the loss-adjusted contract quantity
at metered output and floor it at zero. Condition 18 applies the
intermittent amount. Condition 21.2 defines the hourly intermittent
market reference price (IMRP). Supply resolved eligible quantities and
strikes, multiply the strike less IMRP by eligible MWh, and set the
difference to zero where IMRP is negative. Zero IMRP still earns a
difference. Power sales use the achieved price on the full sold volume.
The synthetic quantities are already resolved. Capacity, loss factors,
index adjustments, source fallback and actual billing reconciliation
are outside this check. [AR6 final terms, Part 5B][ar6]

| GB delivery UTC, 2030 | Sold / eligible MWh | Achieved / IMRP, £/MWh | Sales, £ | CfD difference, £ |
| --- | ---: | ---: | ---: | ---: |
| 31 Jan 22:00 | 2 / 1 | 40 / 50 | 80 | 25 |
| 31 Jan 23:00 | 1 / 1 | 20 / 0 | 20 | 75 |
| 1 Feb 00:00 | 4 / 2 | −10 / −5 | −40 | 0 |
| 1 Feb 01:00 | 3 / 3 | 100 / 90 | 300 | −45 |

January/February accrual is £200/£215. Achieved cash is £360 on
5 February. CfD cash is £55 on 10 March. An alternate achieved series
sets the middle hours to −£10 and £20/MWh. Sales rise to £450 while
the same four CfD differences still sum to £55. This separates the
negative-reference gate from the sign of the achieved sale. The reviewer
also checked 72 combinations spanning zero, negative, near-zero and
above-strike prices and multiple eligible quantities. The maximum
difference was £1.1e−14 against £1e−10. Missing and duplicate terms
were rejected.

A single eligible-MWh-weighted reference is £310/7 per MWh. Applying
`7 × (75 − 310/7)` to the aggregate would pay £215 and overstate
CfD cash by £160, the suppressed negative-reference hour's difference.
An annual approximation can carry a separately supplied sum of interval
cash. A mean reference alone loses the gating information.

The Irish merchant control uses 2 MWh at €50/MWh at 23:30 local on
31 January 2030 and 1 MWh at −€20/MWh at 00:00 on 1 February. Ireland
is on UTC for these dates. Expected accrual is €100 and −€20, with €80
paid on 20 February. The installed meter and no-contract power paths
agree, and the CLI preserves the signed cash. The time-weighted mean
€15/MWh gives €45 on 3 MWh, understating cash by €35. Generation weighting
gives €80/3 per MWh for these observations, with monthly accrual and
payment dates taken separately. No RESS, imbalance or uplift is assumed.

## Standalone storage and solar hybrid

Standalone storage starts empty with 1 MWh of usable capacity. Half-hour
import and export limits are 2 MW and 0.6 MW, and efficiencies are 80%
and 75%. Buying 1 MWh at £8 stores 0.8 MWh. Selling 0.3 MWh at £40/MWh
withdraws 0.4 MWh and leaves 0.4 MWh stored. Losses are 0.3 MWh. This
gives £4 grid cash and £8 of terminal value at £20 per stored MWh.
A separate solve with the hourly mean of £24/MWh idles and earns £0.
That hour loses both the price spread and the timing of the two power limits.

The synthetic solar control produces 3 and 2 MWh at noon and 13:00 UTC
on 31 January 2030. The 2 MW connection exports 2 MWh each hour under
a synthetic £50/MWh two-way strike. The remaining 1 MWh charges the
battery at 80% efficiency. At 62.5% discharge efficiency it can export
0.5 MWh, with 0.5 MWh total conversion loss and no curtailment. The
direct sale earns £80, and the strike difference adds £120. Battery
exports are outside the strike. The two-hour forecast is revised at
11:45 UTC the next day. With achieved noon/13:00 prices of £20/£100,
the rolling case sells at 13:00 for £50. The schedule fixed against the
original £80/£20 forecast sells at noon for £10. Both settle direct
cash of £200 in January. Averaging the two February hours to £60 gives
£30 and loses the £40 distinction between the sale times. The case
checks constrained flows and information timing with synthetic prices.
It does not calibrate a solar profile or model real battery ageing,
reserve activation or market qualification.

## #272 dated analyst controls

The five applicable asset, variant and market contexts each use two
hurdles and three measures. The reviewer derived the expected nominal
cash from the [source inputs](../samples/review) using a separate 60-digit
Decimal/date reference. Base CCGT sells 100,000 net MWh from 100 MW ×
4,000 h × 25%. It consumes 200,000 fuel MWh at 50% efficiency, and the
20,000 tonnes each emitted and stored pay the separate carbon and
transport/storage prices. Its £8m base sale less £6.1m costs leaves
£1.9m on 31 December 2028, after capex of £6m and £4m at prior year-ends.
The delayed case substitutes £11m in 2028 and prorates 2029 output and
fixed cost by 184/365. High gas replaces the full fuel series and keeps
central carbon. Wind uses 160,000 MWh and its own dated real cost basis.

From valuation on 31 December 2026, use signed ACT/365.25. For a nominal
hurdle discount nominal cash by `(1 + r)^(-days/365.25)`. For a real
hurdle additionally divide by `1.02^(months/12)` from the frozen
December 2026 synthetic CPI of 100. These CPI points are separate from
the ONS control. The 2028 service payment on 31 January 2029 is 762 days
and 25 months from valuation. The 2029 service payment on 31 January
2030 is 1,127 days and 37 months from valuation. Factors at the CCGT
10% nominal hurdle are 0.8196809263064875 and 0.7452130917917732.
At the 7% real common hurdle the combined factors are
0.8332614604889647 and 0.7635147971152293.

Each service year bills 100 contracted MW × 1,000 × 0.5 eligibility ×
0.5 paid year = 25,000 billed kW-years. This explicit quantity applies
even before delayed generation and receives no further operating-stub
adjustment. Remove only the £500,000 forecast on 31 January 2029 and
retain £525,000 on 31 January 2030. Divide negative retained PV by the
discounted eligible 25,000 kW-years to solve the flat nominal strike.
Base CCGT central at 10% has a denominator of 20,492.0231576622,
retained PV of −£7,675,320.92064883 and replacement cash of
£9,363,791.04883422. Reinsertion yields zero PV within tolerance.

| Context | Hurdle | Flat LCOE, £/MWh | NPV, £ | Replacement, £/billed kW-year |
| --- | --- | ---: | ---: | ---: |
| CCGT base, central | 10% nominal | 177.618085 | −7,265,480.46 | 374.551642 |
| CCGT base, central | 7% real | 176.137923 | −7,252,767.00 | 368.162844 |
| CCGT base, high gas | 10% nominal | 215.011685 | −10,355,457.44 | 525.340901 |
| CCGT base, high gas | 7% real | 213.531523 | −10,391,751.38 | 518.847091 |
| CCGT delayed, central | 10% nominal | 303.411516 | −7,622,098.01 | 391.954392 |
| CCGT delayed, central | 7% real | 301.539569 | −7,733,969.27 | 391.262545 |
| CCGT delayed, high gas | 10% nominal | 344.797820 | −9,189,481.31 | 468.441876 |
| CCGT delayed, high gas | 7% real | 342.925873 | −9,338,727.61 | 468.297590 |
| Wind, central | 6% real | 56.448298 | 4,060,763.03 | −171.151992 |
| Wind, central | 7% real | 56.969634 | 3,910,709.52 | −167.730248 |

Real-hurdle NPVs use December 2026 pounds. The negative wind strike is
the signed flat value that removes its positive retained PV. Wind has
no gas input, so six high-gas requests skip. Removing the CCGT
`capacity_quote` yields eight unsupported quotes without values,
22 calculated rows and six skips. The check covers a flat quote on
the named stream and standalone asset measures. It covers neither an
indexed quote in this fixture nor a portfolio result.

## Tolerances and scope

The energy runner checks fuel, cost and payment balances within £0.005
or €0.005, MWh within 1e−6, annual LCOE and the pre-discount CPI amount
within 1e−9 in their stated units, and CPI factors within 1e−12.
CLI and Python power ledgers agree as parsed JSON. The separate
#272 reference checks 1,220 values across 30 calculated rows. Maximum
absolute differences are £2.57935e−8 for cash and PV, 9.9174e−13 for
rates, 3.15052e−11 for quantities and 2e−15 for factors. Its respective
limits are £0.005, 1e−10, 1e−7 and 1e−12.

The hash-checked published v2026.12.19 wheel reproduced all six
[pinned captures](baseline-2026.12.19.md). On identical inputs and
locked dependencies the candidate, pre-change master and published
v2026.12.22.1 wheels also agreed byte for byte on those six interfaces
and the standalone central CCGT CLI JSON.

The evidence covers calculation mechanics and the listed source vintages.
Live award terms, outturn calibration, concessions, financing and
jurisdictional coverage require separate evidence. [#188][specialist]
tracks the specialist scope. These fixtures supply no statutory tax,
lender or investment assurance.

[desnz]: https://www.gov.uk/government/publications/electricity-generation-costs-2025
[annex-a]: https://assets.publishing.service.gov.uk/media/69d8efec96c86b7513170229/annex-a-additional-estimates-and-key-assumptions-2025.xlsx
[annex-b]: https://assets.publishing.service.gov.uk/media/6a07221011067c8a15431e0a/Annex_B_-_Example_LCOE_calculator_2025.xlsx
[table-4]: https://assets.publishing.service.gov.uk/media/69ba657326909a14239612e3/electricity-generation-costs-report-2025.pdf#page=25
[ons]: https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7bt/mm23
[ar6]: https://assets.publishing.service.gov.uk/media/65f1ab91133c221271cd3861/cfd-ar6-standard-terms-and-conditions.pdf#page=109
[specialist]: https://github.com/rossmoffat/lconrg/issues/188

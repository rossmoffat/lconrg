# Acceptance evidence

Run these checks from the repository root. Use the full applicable matrix in
.github/workflows/tests.yml before merging, including Studio compatibility checks
when library changes affect it.

```sh
python -m unittest discover -s .github/scripts
uv run --locked pytest tests
uv run --locked --group lint ruff check . .github/scripts
uv run --locked --group lint ruff format --check . .github/scripts
uv run --locked --group quality mypy src noxfile.py docs/conf.py
```

Record commit, package and dependency versions, command, fixture source, timing,
expected and observed results, tolerances and exceptions. Verify clean installed
wheel behaviour without importing the checkout. Keep release regressions separate
from independent financial validation. Never regenerate expected values to clear CI.

For material changes, derive a hand or spreadsheet reference independently, cite
applicable dated rules and record the review. Test boundaries, sign and unit errors,
zero production, negative prices, irregular dates and missing inputs as applicable.
Reconcile sources and uses, volume, cash, debt, restricted balances and tax pools
per entity, period and currency. Record solver convergence and infeasible cases.
For stochastic changes, report seeds, replay, sampling error and failed probability
weight separately from economic defaults. Compare benchmarks on matched hardware.

Document discrepancies, resolution and exclusions. Require external specialist
review of applicable legal and tax interpretations and independent validation
before any lender suitability claim. Agent review alone is insufficient.

The [M0 international reference cases](international-reference-cases.rst) exercise
annual LCOE, dated FX and CPI, discounting, GBP/EUR/USD cash reconciliation and
GB annual replay. The examples document the independent arithmetic and tolerances.


The [M2 power contract reference](architecture/power-contracts.rst) reconciles
eligible and sold MWh, separate PPA, CfD and merchant cash, contract expiry,
index lag and delayed payments. It records the scope of the versioned GB and
Irish hourly rules and the acceptance tolerances.


The [M2 water-service concession reference](architecture/concessions.rst)
reconciles a capped outage deduction, an explicitly relieved take-or-pay
minimum, a capped delivery penalty, and payment across reporting months.


The [M2 external schedule reference](architecture/generation-schedules.rst)
reconciles synthetic fuel, losses, shared connection limits and delayed export
cash through the Python API and the CLI.

The [M2 commercial settlement walkthrough](architecture/commercial-settlement.rst)
ties synthetic metered and service quantities to invoices, adjustments and
payment-month cash. It bridges the GB example to named annual receipts and
reprices one paid capacity year. The example gives reproduction commands,
independent arithmetic, tolerances and the scope of the prior analyst checkpoint.

The [M3 construction reference](architecture/construction.rst) checks both
funding orders against independently calculated draws in pence. It reconciles
the six-month delay, contingency usage and cash shortfall at commissioning.

The [M3 debt reference](architecture/debt.rst) reconciles a synthetic sterling
facility and its construction cash to the penny. It checks the stub accrued at
two floating fixings, capitalisation, fees and the maturity balloon. The
runnable example gives the exact Python entry point and zero-pence tolerance.
Companion checks reconcile a two-payment annuity and a partial refinancing
with separate cash and principal movements for both facilities.

The [M3 UK tax reference](architecture/uk-tax.rst) checks allowance pools
and losses in pence across 1 April 2026 and reconciles liability to cash.
The July–June hybrid checks upward rounding even when nearest rounding
would give a different result. The reference records scope exclusions and
the human specialist gate.


The [gross CCGT revenue reference](analyst-guide.rst#analyst-gross-revenue)
uses synthetic analyst inputs in one shared-basis file or separate files.
The two-year independent receipt and NPV controls use a half-penny absolute
tolerance. The annual capacity quote excludes only the selected payment
and reconciles to zero NPV with the full returned rate. The dated NPV
control uses actual December CPI of 100, annualized forecast growth of
2%, and discount powers of 365/365.25 and 731/365.25. It yields
−£643,846.50 at the same operating cash amounts. Tests also compare Python
and CLI and replay with the original files moved.

The [net market profit reference](analyst-guide.rst#analyst-market-profit)
reconciles three signed input forms to gross merchant energy less fuel and
carbon emissions. The independent half-year control gives 100,000 net MWh,
100 installed MW-years and a separate 50,000 billed kW-years. The annual
control uses a 100 MW plant for a full operating year. Its £26/billed
kW-year replacement reconciles to zero NPV at half-penny
absolute tolerance. The dated case uses 183/366 operating days and signed
elapsed days divided by 365.25 for discounting. The tests confirm identical
LCOE, the retained CO₂ transport and storage deduction, annual and dated
CLI/Python parity, and replay after the CSVs are moved.

The [M3 Irish tax reference](architecture/irish-tax.rst) checks separate
actual and unlevered loss vintages, ordinary original-cost plant allowances,
dated CT and withholding payments, two-month VAT and the terminal Part 35D
restriction and allowance add-back in EUR cents. It records
the independent technical arithmetic, scope exclusions and pending specialist
acceptance for #164.


The [split CCGT fixture](analyst-guide.rst#analyst-split-case) models
100 MW at a 25% load factor for 4,000 hours, yielding 100,000 net MWh.
At 50% efficiency the plant uses 200,000 MWh of fuel. Applied to 0.2
tonnes per fuel MWh, 50% capture leaves 20,000 tonnes each emitted and
stored. Fuel and emissions cost £5,000,000 and £500,000. Transport and
storage cost £100,000. Gross energy receipts are £8,000,000 and the
equivalent signed market profit is £2,500,000. Add £500,000 ancillary
receipts and £1,000,000 capacity receipts (50,000 billed kW-year at £20).
Fixed and variable O&M cost £400,000 and £100,000. Both routes therefore
give £3,400,000 net cash in 2027 against £10,000,000 capex in 2026. At
the 10% nominal hurdle the NPV is −£6,909,090.91. Excluding the capacity
payment, the full-precision quote of £172 per billed kW-year restores
zero NPV. The cash tolerance is half a penny and the quote tolerance is
£0.0000000001 per billed kW-year. The real 2026 LCOE is £171 per net MWh
with the same numerical tolerance.

`tests/test_split_case.py` verifies complete-case and split-case CLI and
Python parity, annual DCF and LCOE ledgers, exact replay bytes and hashes
from a different working directory, and an existing dated CPI conversion.
In the dated control the 2% growth at a December-to-December interval
converts £10,000,000 in 2025-12 prices to £10,200,000 in 2026-12 cash.
The pinned market month takes precedence over a conflicting legacy year.
These controls cover source composition and compatibility with existing
measures.


The [review preview fixture](analyst-guide.rst#analyst-review-preview)
at #269 independently expected six asset/variant/market combinations. Five applied,
and wind had no gas-priced quantity to change in the sixth. Two hurdles
and three requested measures yield 36 rows, with 10 planned LCOEs, 20
unsupported dated measures and six explained skips. In 2029 the delayed
CCGT uses gas at £44/MWh of fuel in real December 2026 prices and retains
carbon at £27/tonne nominal from the central file. Its £11,000,000
scheduled in 2028 replaces the £6,000,000 and £4,000,000 originally
scheduled in 2026 and 2027. These are exact source and run-list controls.
That version of the review emitted no project value.

The tests check order and unique IDs, CLI and Python output parity,
replay without the original files, missing and swapped receipts,
LCOE-only operation, non-overlapping market files with different source
bases, partial curve replacement, malformed inputs and the local editor
schema. The independent reviewer derived the run counts from the submitted
inputs and found that swapped receipt bindings and ignored legacy market
declarations could misstate the plan. The preview now checks both before
planning the affected measure, with regression tests for each.

The [dated GBP real-hurdle reference](reference.rst#dated-real-project-npv)
for #270 extends the shared-cost example with actual January to March 2027
CPI of 106, 107 and 109. Forecast rates for 2027–2029 are 12%, 6% and −2%.
At a 7% real hurdle, the March 2027–2029 payments use CPI 109,
120.411088190577 and 125.156208798727. Independently divide the nominal
receipts less fuel by each payment's CPI, then deduct the real source
costs divided by their own CPI. Apply the real hurdle over signed elapsed
days of −1, 365 and 730 divided by 365.25. Multiplying those discounted
cash amounts by April 2027 CPI (110.034278429870) gives a valuation-month
NPV of −£94,917,138.01. Multiplying them by December 2026 CPI (104) gives
the reporting NPV of −£89,711,883.37. Moving valuation to the first payment
on 31 March gives exactly one for its nominal discount factor and
−£89,695,266.74 in December prices.

The signed market-profit control independently applies 183/366 of the
200 MW plant's operating year. A margin of −£19,600 per installed MW-year
escalates from November 2027 CPI 98 to December 2028 CPI 106. After
£1.5m other receipts and £0.5m retained expenses, the nominal payment is
−£1.12m. Capex is −£3m on valuation. Reporting in November 2027 prices
gives −£3,881,153.70 at an inherited 10% real hurdle and
−£3,907,596.12 at the explicit 7% benchmark. The test retains the fuel
and emissions exclusion and checks ancillary and capacity receipts.

The independent reviewer used a separately written 50-digit Decimal/date
oracle and compared both Python APIs. Across 220 assertions the maximum
absolute differences were £3.54e−8 for cash and PV, 5.87e−16 for factors,
and 6.34e−14 for CPI, against absolute tolerances of £0.005 and 1e−12.
The reviewer also checked annual basis guards, missing or invalid CPI,
flat CPI, unchanged nominal NPV, and the installed-MW stub. The review
found a CPI vintage needing CSV formula escaping. The export now uses the
same treatment as the existing CPI audit CSV while retaining the input
text in JSON. `tests/test_dated_real_dcf.py` verifies API/CLI parity and
byte-for-byte replay of JSON and CSVs after the original sources move.


The [dated capacity reference](reference.rst#dated-capacity-break-even)
for #271 uses a 10% real hurdle at 31 December 2027 and reports in
December 2026 prices. In the synthetic service window 2028–29,
`0.2 MW × 1,000 × 0.5 × 0.5` supplies 50 billed kW-years for
31 January 2029. The second period supplies 80 billed kW-years for
31 December 2030. GBP 40 and GBP 60 for pre- and post-window service
remain on those same settlement dates. GBP 30 from another capacity
stream also settles on 31 January 2029.

The retained nominal cash by date is −£1,000, £90, £70, £50 and £60.
For each payment the independent reference divides December 2026 CPI
of 100 by payment-month CPI (110, 130, 140, 150 and 160 respectively)
and discounts over signed ACT/365.25. The retained PV is
−£745.369569828954. The flat denominator of 69.76293949950655 gives
£10.68432000108347 per billed kW-year. Multipliers 1.2 and 1.35 give
a denominator of 89.35002082088686 and an indexed quote of
£8.34213090250017 per billed kW-year. Independently inserting the indexed
rate gives nominal replacement receipts of £500.52785415001028 and
£900.95013747001851, and a zero PV in December 2026 prices within the
documented tolerance.

The fresh reviewer used a 60-digit Decimal/date oracle, worked from
cash grouped by settlement date, and checked both the Python API and
the CLI. The 1,924 numerical comparisons for the synthetic fixture and
date permutations passed. Maximum errors for the main controls were
£4.80e−10 for cash/PV, 6.15e−15 for the rate, 1.61e−16 for the factors
and 1.99e−12 for the denominator. The largest independently reinserted
NPV across the date permutations was £2.15e−13. The #259 half-year
checks gave identical gross and net quotes of £26.01291804406069 on
31 December 2028 and £26.22419765248149 when payment moved to
31 January 2029. These technical controls use only synthetic inputs.

The [M3 cross-border reference](architecture/cross-border.rst) reconciles
a EUR project's USD principal, interest and swap, forward purchases,
collateral, dividend limits, withholding and noncash translation. Run
`uv run --locked python docs/examples/debt/cross_border.py` to compare
the debt and settlement APIs with both independently derived paths to
the cent. The assumed withholding rate has no jurisdictional significance.

## Executable asset review

The [worked CCGT and wind review](analyst-guide.rst#analyst-review-preview)
for #272 links preview, dated execution, the source audits and offline replay.
Use `uv run --locked pytest tests/test_review.py tests/test_editor_schemas.py`
for regression and offline schema coverage. Follow the guide for the clean
installed-wheel and unrelated-working-directory checks. The independent
reference uses dated synthetic cash in pounds, signed ACT/365.25, pinned
December CPI of 100, and 2% annual forecast growth compounded monthly.
It derives the five applicable contexts under plant and benchmark hurdles.
The capacity control reinserts the full strike on 31 January 2029 and
retains the forecast for 2029 service on 31 January 2030. This is technical
evidence for [#187](https://github.com/rossmoffat/lconrg/issues/187).

The [M3 project-company waterfall reference](architecture/project-waterfall.rst)
covers six synthetic GBP periods with negative and zero unrestricted cash,
two senior facilities, two reserves, junior and shareholder arrears and
a constrained distribution. It reconciles total cash in each period to
the penny. The independent review also derived an allocation from
cumulative claims and eligible reserve capacity for 500 seeded cases.
Across 3,006 periods and 210,921 numerical and structural comparisons, no
differences remained. Review identified that iterator inputs or mutable
lists could drop or alter cash obligations. The API now snapshots postings
and reserve rules and verifies their types before allocation. These
controls cover technical cash allocation under supplied terms.

## Financing coverage and equity returns

The [#168 workbook control](architecture/financing-returns.rst) checks
contractual DSCR, both CFADS present values, gearing, equity NPV and
annual and ACT/365F IRRs with two roots. Year-one service due is £60m
against £45m paid. The £20m restricted balance gives no reserve credit.
Year three is represented with an explicit unavailable DSCR.

The independent reviewer checked the installed wheel in Python 3.12.14
using 60-digit decimal arithmetic. The 9,094 checks include 160 seeded
cases, 81 invalid inputs, exact date boundaries, and IRR reinsertion.
Maximum absolute differences were £0.000000208 for cash and PV,
2.86e−15 for ratios, 2.99e−16 for factors, and 1.07e−14 for IRR rates.
The controls used half a penny for cash and 1e−12 for ratios, factors
and IRR rates. Review caught a reused account mapping, omitted maturity
and ambiguous input shapes. The calculator now snapshots each row as it
arrives, requires a maturity observation for a supplied loan window and
rejects unlabeled equity cash and empty cash eligibility.

## Annual debt sizing

The [#169 annual sizing control](architecture/debt-sizing.rst) supplies £66m
of CFADS in each of two years. At 1.20× DSCR and 10% interest, the service
ceiling is £55m each year and its end-of-year PV is £95.45454545m. A 60%
limit on £150m of eligible cost caps opening debt at £90m. Contractual
service of £51.85714286m each year gives 1.27272727× coverage and zero
principal at maturity.

An independent forward capacity bound and a whole-principal feasibility
enumeration checked the sizing logic. The installed-wheel review passed
39,331 comparisons across 510 static paths with 2,370 periods and six
feedback runs. It rejected 72 invalid inputs. Its maximum static errors
were £4.77e−14m in cash, 1.92e−15 in ratios and 5.40e−17 in discount
factors. The maximum cash difference in the feedback control was
£4.03e−9m. The absolute tolerances were 1e−8 in cash units and 1e−12
for ratios and factors. The review checked exact ties between cash
interest capacity and the unconstrained PV. Cases with an exhausted
iteration budget expose residuals and no funded result.

## Covenants and economic debt workout

The [#170 workout control](architecture/debt-workout.rst) reconciles a
breach, cure, sweep, distribution, sustained payment default and two
post-default cash recoveries. The default claims of 94 pence settle
through 8 pence in concessions and 74 pence in cash, with 12 pence
remaining unpaid. The project retains six restricted pence after the
senior claim is settled. Cash and principal reconcile to zero pence.

An independent Fraction and cumulative-priority oracle verified the
clean installed wheel on Python 3.12.14. It passed 417,005 exact comparisons
across 486 paths and 4,146 periods, including 276 defaults, and rejected
769 invalid inputs. The comparison covered opening arrears, sequence and
funding limits, the effect of sponsor cure on DSCR eligibility, and
restricted cash remaining when its eligible debt was extinguished.

## Frozen financing stress replay

The [#171 reference](architecture/frozen-financing.rst) uses one sterling
commitment of 900 pence and three annual principal instalments
of 300 pence. The base case and the production, FX and coupon stresses
all reload the same saved terms. The test uses zero-penny tolerance
for cash and principal and exact fractions for the covenant tests.

Lower production and a 0.75 GBP/EUR operating quote each cause two
consecutive unpaid closes and economic default on 31 December 2028.
Both use 60 restricted pence in three 20-pence draws. The production
case leaves 16 pence unpaid after a 40-pence recovery. The FX case
clears the debt after maturity and retains 20 pence. A 2,000-basis-point
fixing observed at the 2027 close first changes the coupon in 2028.
Coverage falls to 432/414 there, service stays current, and a
nine-pence sweep operates. The covenant clears at maturity.

The independent reviewer derived the control before reading implementation
results and repeated the comparison on the final installed wheel. The
oracle matched all 16 reference closes and 4,000 closes in 1,000 seeded
paths, including 318 defaulted paths, 942 reserve draws, 600 reserve
replenishments and 558 sweeps. Monetary amounts, dates, exact coverage
ratios, and cash and principal identities agreed.

Review found that omitted fields in saved terms could restore defaults,
and that rounding reported sizing fractions could shift a principal
instalment and cause a false breach. The final installed wheel rejected
114 JSON schema mutations and matched three independent minor-unit
rounding controls. All three paid at maturity with the expected coverage.

## External joint market paths

The [#173 synthetic example](architecture/market-paths.rst) checks 48
values across two weighted paths and one named stress on 28 and 29
February 2028. The exact decimal weights 0.25 and 0.75 sum to one. The
windy leap-day path retains GBP -6 per MWh power, 19 m/s wind, 0.89
GBP per EUR and an annualized sterling nominal rate of -0.002.
High-gas has GBP 99 per MWh of fuel on that same date and no weight.
Replay after removing the source files preserves all values and both
original file hashes.

A fresh reviewer used Python 3.12.14 and PyArrow 25.0.1 in a clean,
isolated install. All 39 independent checks passed, including typed
Parquet replay, exact weight and source-hash controls, absent dates,
invalid observations and an unweighted stress. Review reproduced a
leading-hyphen manifest filename that could be captured but failed
on replay. The final wheel accepts the same basename at both entry
points, and the regression test exercises that round trip. The example
also passes in a core install without PyArrow. The six compatibility
captures match both the prior published 2026.12.22.1 wheel and the
pre-change master build byte for byte.

## Conditional asset risk

The [#174 weather control](architecture/asset-risk.rst) binds the windy
path's two supplied wind observations of 14 and 19 m/s. Squaring each and
dividing by eight gives 24.5 and 45.125 MWh. Zero residual preserves both
amounts and the supplied 104 and 98 MWh demand exactly. The tests also
check named stresses, original source hashes and offline market replay.

The [statistical fixture](../tests/test_asset_risk.py) uses 12,000 independent
seeds and covers uniform first and second moments, half-probability event
frequency and same-period, lagged and cross-lagged dependence. For latent
correlation r, a pair of half-probability event indicators has expected
product 1/4 + asin(r)/(2π). Two uniform quantiles have expected product
1/4 + asin(r/2)/(2π). It derives correlations from the supplied matrix and
lag from the explicit persistence, using a two-sided Hoeffding bound and
union bound at familywise error 1e-6 on the bounded statistics.

The independent installed-wheel reference used 40,000 seeds starting at
2,702,190, three monthly observations, persistence −0.7, and a rank-two
correlation built from the dot products of (1, 0), (−0.6, 0.8), (0, 1) and
(0.8, 0.6). The first two factors were half-probability events, and the
remaining two uniform. For a signed event and signed uniform quantile the
expected product is 2 asin(r/√2)/π. It passed all 62 controls at absolute
tolerances 0.015263 for statistics in [0, 1] and 0.030526 for signed
products. Maximum errors were 0.00605 and 0.009544, respectively.
Deterministic quantities matched exactly in all 120,000 periods.
The reviewer also checked 184 invalid inputs and callback failure.
The first wheel split perfectly dependent binary events due to numerical
noise in the null space. The corrected wheel passed the reproduced case,
2,400 perfect-correlation paths and 200 embedded perfect-pair controls.
These results verify sampling mechanics in Python 3.12.14 with NumPy 2.5.5.
Asset calibration and cross-platform bitwise replay remain unverified.

## Seeded financed simulation

The [#175 sterling control](architecture/financed-simulation.rst) reconciles
exact 100-pence scheduled principal, actual repayment and unpaid balances
on two weighted paths and an unweighted stress. It demonstrates an observed
default weight of 1/4. An injected failure on one of 17 windy draws has an
exact missing weight of 3/68. The tests replay both a failed draw and economic
defaults, compare Monte Carlo with the existing asset-risk API, and compare
financing rows with direct frozen-financing replay. They check one sample
per Latin hypercube innovation stratum before dependence, and exact output
equality across reordered paths, worker counts and batch sizes on the same
runtime.

The independent reviewer tested the installed candidate wheel on CPython
3.12.14 with NumPy 2.5.5. Across 5,590 draws, 4,809 cash and debt
reconciliations and 16,770 worker comparisons were exact. All 22,288
reconstructed Latin hypercube cells occupied their expected strata.
The reviewer matched 2,795 Monte Carlo draws to the existing conditional
sampler, replayed 316 individually selected draws (48 failures and 128
economic defaults), and rejected 146 invalid cases. A separate reference
matched 2,056 seed triples and 8,224 marginal values. The maximum absolute
marginal difference was 2.23e−16 against 1e−12. Two discrepancies found
in review involved numeric settings in worker threads and changes to
saved design fields. The final wheel passed the corrected controls,
including 126 comparisons and replays with non-default numeric settings.

The hash-checked v2026.12.19 wheel reproduced the six pinned captures.
On the same legacy inputs, the candidate's isolated wheel captures matched
the published v2026.12.22.1 wheel and pre-change master wheel byte for
byte. These controls verify the simulation mechanics on one runtime.
Calibration and cross-platform replay remain unverified.

## Conditional risk and uncertainty

The [#176 reporting example](architecture/conditional-risk-report.rst)
uses market weights 0.70 and 0.30 with a failure and an unweighted stress.
Exact checks reconcile 0.90 calculated mass, 0.10 failed mass, unconditional
default bounds [0.10, 0.20] and calculated-only default probability 1/9.
The worst 20% of measured lender loss is 380/9 pence, splitting the 20p
observation at the tail boundary. The installed example compares the full
report across worker counts on the same build.

The independent check uses a separate two-close facility with 50p due each
close and economic default after two missed closes. Weighted terminal losses
of 0p, 10p, 0p, 20p and 65p carry masses 0.30, 0.30, 0.10, 0.10 and
0.10. A failed draw accounts for the remaining 0.10. This gives calculated
mean loss 115/9 pence. At the 4/9 percentile the loss is 0p and strict
exceedance is 5/9. For expected shortfall use 0.10 at 65p and 0.08 at 20p,
giving 45p over a tail with mass 0.18. The first breach masses are 0.20
and 0.40 at the two closes, and final cumulative bounds are [0.60, 0.70].
Observed default mass is 0.10. The independent pairwise variance calculation
gives loss variance of 9,800/81 pence squared between paths and 7,100/27
within paths.

On the corrected wheel in CPython 3.12.14, the independent reference
passed 188,973 exact comparisons and 1,150 correlation checks. Maximum
correlation error was 2.22e-16 at an absolute tolerance of 1e-12. The
review generated 680 weighting and threshold reports, nine recovery
reports and 64 exact single-draw replays. It rejected 59 invalid inputs
and four reproduced manifest mismatches involving method, seed, financing
or draw identity. The randomized cash controls used seeds 812300–812459.
The reporting controls use synthetic data. Calibration and cross-platform
bitwise replay remain unverified.

The hash-checked published v2026.12.19 wheel reproduced all six pinned
captures. All six legacy captures from the candidate match the published
v2026.12.22.1 wheel and pre-change master build byte for byte on the same
inputs. The installed `lconrg run --json` executable produces identical
central GB CCGT JSON across those three builds. The conditional risk
example also passed using the candidate wheel from a separate directory.

## Rolling dispatch

The [#178 dispatch reference](architecture/rolling-dispatch.rst) uses a
lossless two-period synthetic store to distinguish when a price is
published, when electricity is delivered and how committed actions are
valued. The rolling run earns GBP 0 at either second-interval outturn
of GBP 30 or GBP 80 when the first decision sees GBP 10 then GBP 6.
Perfect foresight earns GBP 20 or GBP 70. With GBP 10 then GBP 30 visible
at the first decision and GBP 20 realised in the second interval,
rolling dispatch carries 1 MWh and earns GBP 10. The example checks
actions, carried energy and outturn cash at an absolute tolerance of
1e-8 and includes a half-hour pair and an infeasible terminal target.

The independent reviewer used a separate signed-export formulation.
With export x in MW, an opening inventory E and elapsed hours dt, every
cumulative sum of x times dt must lie in [E − 1, E] MWh and the final
sum must equal E for zero terminal energy. On the isolated wheel with
CPython 3.12.14, NumPy 2.5.5 and SciPy 1.18.1, 25 rolling/hindsight pairs
matched independently derived values within 1e-9 MW, MWh and GBP. The
review covered negative prices, different interval lengths, a UK clock
change, exact publication cutoffs, state carry and solver failure.
The corrected wheel distinguished genuine infeasibility from a HiGHS
model error and a node limit from a generic backend error. It
retained the SciPy status code and the underlying diagnostic.

The hash-checked v2026.12.19 wheel reproduced all six pinned captures.
Against the same legacy inputs, the installed candidate matches the
published v2026.12.22.1 wheel and the pre-change master build byte for
byte on all six captures and the central GB CCGT command-line JSON.
The rolling example also passed from the installed wheel with the
dispatch extra. The synthetic model tests dispatch mechanics.

## Thermal unit commitment

The [#179 thermal reference](architecture/thermal-dispatch.rst#worked-reference)
enumerates two feasible schedules across a £100, £10 and £200 price path
with the third interval unavailable. On/on/off earns £110 in sales and
pays £60 for fuel and carbon. It earns £10 after a £40 start and loses £10
after a £60 start, when all-off is optimal. The installed example
reconciles rolling and hindsight schedules and margins to 1e-8 MW and GBP.

A separate Fraction oracle enumerated commitments and integer MW paths
on 200 seeded rolling and hindsight pairs (179000–179199). For each
commitment and choice of fuel segments, integer segment endpoints, ramp
increments and capacity bounds give an integral vertex for these fixtures,
so the enumeration includes a continuous optimum. The reviewer also used
39 targeted runs and 162 price and availability controls with signed
electricity, fuel and carbon prices. The tests include a derating just
below minimum, carried minimum on and off time, forced outage, infeasible
opening obligations, separate ramp and transition caps, fuel and
carbon reconciliation and a forecast revised after the first decision.

The installed wheel matched 27,427 comparisons per runtime across
1,103 solves, including 37 infeasible solves, and rejected 91 invalid
inputs. Maximum absolute difference was 1e-6 in the HiGHS objective
against an absolute tolerance of 1e-5. Both runtimes used CPython 3.12.14.
The locked runtime used SciPy 1.18.1 and NumPy 2.5.5. The compatibility
check used SciPy 1.17.0 and NumPy 2.3.5. On the older version, review
reproduced a false infeasibility and a suboptimal load with presolve
enabled. Both corrected controls pass with thermal presolve disabled.
The locked backend can emit a native diagnostic even when it returns a
valid optimum. Tied schedules can differ across runtimes. The checks
cover short synthetic horizons. Large-window performance and asset
calibration remain unmeasured.

The hash-checked published v2026.12.19 wheel reproduced the six pinned
captures. The installed thermal candidate produced the same six legacy
captures and central GB CCGT CLI JSON byte for byte as published
v2026.12.22.1 and the pre-change master wheel on identical inputs.

## Battery dispatch

The [installed reference](architecture/battery-dispatch.rst#worked-reference)
uses two half-hours with 0.8 charge and 0.75 discharge efficiency. Buying
1 MWh for £8 stores 0.8 MWh. An export cap of 0.6 MW allows the sale of
0.3 MWh for £12 and leaves 0.4 MWh. At £20 per stored MWh the £4 cash
margin and £8 terminal value give a £12 optimum. At £40 per stored MWh,
inventory is more valuable than the £30 per withdrawn MWh from export.
The optimum then keeps all 0.8 MWh, with −£8 cash plus £32 value.

With zero initial and terminal inventory, a £10/£6 forecast yields
£0 rolling cash whether the late second outturn is £30 or £80. The
separate hindsight benchmark earns £20 or £70. A £10/£30 opening
forecast leads rolling dispatch to carry 1 MWh and settle at a £10
margin when the second price realises £20.

An independent three-hour check starts with 0.5 MWh stored and 1.5 MWh
usable. It adds 0.5 MWh at a £7 cost, commits 0.5 MW of downward reserve
in the first hour and 0.4 MW upward in the second, then replaces the
battery with 2 MWh at a £11 cost. With 0.8 efficiencies, 0.9 hourly
retention, 0.1 MWh per hour calendar fade and 0.1 capacity fade per
MWh of cell throughput, the end energy path is 1.25, 0.25 and 0.8 MWh.
The usable capacity path is 1.82, 1.6325 and 1.82 MWh. The second step
can deliver full upward reserve from its remaining 0.25 MWh. The third
step discards that energy on replacement. At £−10, £40 and £−4/MWh,
grid cash is £42. After £18 in event costs, cash is £24 before any
contracted reserve fees. The final 0.8 MWh contributes £4 separately.

The independent Fraction reference enumerated two-period charge and
discharge directions and intersected feasible signed cell-increment
half-planes for 300 seeded rolling and hindsight pairs (180000–180299).
Including targeted controls, the corrected wheel matched 22,935
comparisons across 623 runs and 878 solves per runtime, including 110
infeasible solves. CPython 3.12.14 covered SciPy 1.15.0, 1.17.0 and
locked 1.18.1 with NumPy 2.3.5 or locked 2.5.5. Maximum differences
were £0.00000139 in the objective, £0.00000159 in settled cash plus
terminal value, and 0.000000625001 MWh in energy balance. Absolute
tolerances were £0.00001 and 0.000001 MWh. An additional 100 locked
hindsight solves at 1,000 times the original energy and power scale
passed, including 18 infeasible solves. The review rejected 116 invalid
inputs and reproduced and verified fixes for a near-integer mode
whose rounded vector was infeasible and schedules that started inside
a delivery interval. These are synthetic controls. Asset calibration,
actual reserve activation and long-horizon performance remain unverified.

The hash-checked v2026.12.19 wheel reproduced all six pinned captures.
The installed candidate matched published v2026.12.22.1 and pre-change
master byte for byte on the same six legacy captures and central CCGT
CLI JSON. The installed battery example passed with the dispatch extra,
and the headless battery API ran with a supplied solver without SciPy.

## Renewable hybrid settlement

The [#181 hybrid reference](architecture/hybrid-dispatch.rst#worked-reference)
reconciles 5 MWh available to 4.5 MWh exported and 0.5 MWh lost in
conversion. The 2 MW connection protects 4 MWh of direct renewable sales
eligible for the synthetic two-way strike. January cash is £200 and the
battery carries 0.8 MWh into February. On the spike path the timely
revision raises February cash from £10 to £40. A late revision cannot
change the first February commitment. The fixed schedule loses £30 on that
path and £18 averaged across the weighted paths. On the matched M5
example the rolling and precomputed default weights are 2/5 and 1.

A fresh reviewer modelled cell energy in 0.1 MWh ticks for 300 rolling and
hindsight pairs with seeds 181000–181299. AC quantities are multiples of
1/8 MWh and the 0.8 and 0.625 efficiencies yield integral cell increments.
For these fixtures the state and movement constraints form an integral
difference-constraint system, so the enumeration includes a continuous
optimum. The 1,444 solves included 131 infeasible cases. Across the
48-hour cash and timing reference, discrete oracle and GB/IE clock and
headroom controls, 38,914 comparisons passed on the clean installed
wheel with CPython 3.12.14, NumPy 2.5.5 and SciPy 1.18.1. Maximum
differences were 4.44e-16 MWh, £2.85e-14 cash and £1.43e-14 objective at
absolute tolerances of 1e-6 MWh and £1e-5. The review rejected 277 invalid
inputs and reproduced and verified fixes for changed committed states
during settlement and roundoff withdrawals from an empty store. M5 replay
matched 24 draws exactly, including a two-worker control. The failed-path
control retained 2/5 of failed weight.

For the matched £80, £10 and −£80/MWh paths, 11 alternating timed batches
after one warmup per mode gave medians of 3.813 ms (3.571–5.249 ms) fixed
and 162.610 ms (151.896–198.650 ms) rolling on one x86-64 runtime with the
same package versions. Each batch rebuilt, dispatched where applicable,
and settled 144 deliveries. The comparison excludes schedule design,
file I/O, financing and cold imports. These short synthetic paths do not
establish long-horizon performance, real-asset calibration or contractual
suitability.

The hash-checked published v2026.12.19 wheel reproduced all six pinned
captures. The installed candidate matched the published v2026.12.22.1
wheel and pre-change master on those six legacy interfaces and the
central GB CCGT CLI JSON byte for byte.

## Group ownership and funding

The [#183 sterling reference](architecture/group-funding.rst#worked-reference)
uses a holdco with 100p and a JV with 10p available and 70p restricted.
The holdco draws 50p externally and lends 90p to the JV. The JV pays
3p interest, repays 20p of principal and pays a 12p dividend. Closing
cash is 95p at the holdco, 65p available at the JV and the original
70p reserve. The 230p total equals 180p opening cash plus the 50p draw.
Four paired transfers have 125p on each side. Closing principal is 50p
external and 70p intercompany. Every amount is checked to zero pence.

The holdco's legal economic interest moves from 3/5 to 2/5 while its
declared joint control remains in force. Tests cover a dividend settled
after the record date, native USD debt at a EUR-functional entity, and a
same-day payment funded by an earlier draw. They reject excess or
cyclic ownership, a 96p payment with 95p available, a direct reserve
debit and substituting the JV reserve for the holding company's account.

## Group cash consolidation

The [#184 GBP reporting reference](architecture/consolidation.rst#group-consolidation-reference)
uses EUR legal accounts and an 80% controlled subsidiary. External cash
at settlement rates is £51.00 less £1.76 withholding and £3.52 paid to
outside shareholders. Opening cash of £80.00 and cash FX of £12.88
reconcile to £138.60. The subsidiary holds €105 unrestricted and €25
restricted. The parent's €24 cannot fund a €25 payment. The cash FX
bridge is independently reconciled from opening, settling and closing
rates. The example compares reporting minor units exactly.

The public installed-wheel example also checks £90.00 of eliminated
closing principal. Tests check the separate principal, interest and
dividend cash legs, the gross dividend cap including withholding,
ownership through multiple paths, cash across a joint-control perimeter
and missing exact-date rates. The scenario supplies the withholding,
caps and any noncash translation reserve components.

A fresh reviewer used each day's ending native balance multiplied by the
next rate change as a separate cash FX calculation. On the installed
wheel with CPython 3.12.14, NumPy 2.5.5 and pandas 3.1.2, the reference
passed 73,586 exact comparisons and rejected 1,711 invalid inputs. The
500 seven-day portfolios used seeds 184000–184499, reporting and cash
accounts in GBP, EUR and USD, indirect economic interests and control,
and loans and dividends crossing the group perimeter. Additional
controls checked a full principal repayment, inverse FX, a loss and
subsequent restoration of control, and all integer gross caps below the
reference dividend. The results apply to the synthetic inputs and
cash-only accounting scope.

The hash-checked published v2026.12.19 wheel reproduced the six pinned
captures. On identical inputs the isolated candidate, pre-change master
and published v2026.12.22.1 wheels produced the same six legacy captures
and standalone central GB CCGT CLI JSON byte for byte.

## Financed international portfolio stress

The [#185 installed-wheel reference](architecture/portfolio-stress.rst#portfolio-stress-reference)
sizes and freezes $100 of independent senior debt for each of a GB and
Irish borrower. Base coverage is 1.25x. On the shared stress path each
forward adds $10 to translated operating cash. Healthy and shocked CFADS
are $110 and $70 with unchanged debt service. Joint group DSCR is 1.10x
with neither shock, 0.90x with one, and 0.70x with both. The Irish
covenant blocks distributions at 1.10x, and legal cash remains in the
borrower accounts. A GB-only shock leaves £10 in Ireland with £30 of
GB arrears.
An Irish-only shock leaves £5 in GB after its £5 distribution and does
not trigger the example's designated group default.

The exact common and independent laws yield 5th-percentile group DSCR
of 0.70x and 0.90x. Contractual group default weighs 10% for both,
and any borrower default weighs 10% and 19%. The checks compare frozen
commitments, signed hedge settlements, translated local liquidity and
debt, and conditional weights at zero numerical tolerance. Tests cover
market times conditional weight multiplication, quantile boundaries,
order-independent replay and rejection of incomplete, duplicate and
incompatible draws.

The independent Fraction reference ran on the installed wheel with
CPython 3.12.14, NumPy 2.5.5 and pandas 3.1.2. It passed 175,269 exact
comparisons and rejected 257 invalid inputs. The 500 seeded portfolios
used seeds 185000–185499, two weighted FX paths and four joint draws per
path, with reordered input and frozen-terms JSON replay. The 8,000 local
rows included 4,580 reserve draws, 2,004 half-minor-unit hedge settlements,
989 operating FX ties and 2,000 hedge losses. A two-close check covers
a floating-rate reset, an equity cure, acceleration and the treatment
of subsequent scheduled service. Review found and verified fixes for
ambiguous borrower designations and duplicate fixing rows.

An independent all-sterling control funds £80 scheduled service from
£100 or £60 CFADS per borrower. A single shock gives exactly 1.00x group
coverage with £20 local arrears and £20 in the other borrower. Coverage
strictly below 1.00x weighs 10% under common shocks and 1% under
independence. Any local default weighs 10% and 19%, and mean arrears are
£4 in each. These controls quantify synthetic financing outcomes. Real
asset dependency, lender terms and statutory restrictions require
separate evidence.

The hash-checked published v2026.12.19 wheel reproduced all six pinned
captures. The isolated candidate matched the pre-change master and
published v2026.12.22.1 wheels byte for byte on the six legacy captures
and central GB CCGT CLI JSON with identical inputs and locked runtime
dependencies.

## Independent energy and contract cases

The [#187 engineering references](energy-validation.md) give the source
vintages, hand and Decimal derivations, installed-wheel results and
tolerances for DESNZ, ONS CPI, GB CfD and Irish merchant wind, CCGT,
standalone storage and solar hybrids. They include interval aggregation
counterexamples, dated #272 capacity and NPV checks, offline replay and
the pinned v2026.12.19 compatibility check.

## Concessions, financing and country coverage

The [#188 coverage register](finance-coverage-validation.md) records
independent synthetic controls for availability and throughput concessions,
UK and Irish tax, sculpted debt, covenant failures, USD hedges and
international consolidation. It links the installed-wheel reference and
records exclusions and the independent specialist evidence deferred to
[#308](https://github.com/rossmoffat/lconrg/issues/308). M8 uses the
[technical validation scope](roadmap.md#m8-technical-validation-scope).

## Performance, replay and packaging

The [#189 performance evidence](performance-validation.md) records full-size
public API measurements, independent output checks, the clean wheel and
pandas matrix, and the installed v2026.12.19, M7 and published v2026.12.22.1
comparisons. It specifies the annual contractual closes used for the monthly
risk workload and the solver and scope of the 8,760-hour dispatch test.

## Assurance and limitations register

The [#190 assurance register](assurance.rst) links the frozen evidence for
M0–M8 and gives an installed Python and CLI walkthrough. It records the
scope of the compatibility and performance claims, outstanding comparator
differences and the inputs available for a separate M9 readiness review.

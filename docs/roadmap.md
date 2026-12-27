# Infrastructure finance delivery

[Coordinator and current queue](https://github.com/rossmoffat/lconrg/issues/136)
· [Operating procedure](coordinator.md) · [Acceptance evidence](validation.md)

The baseline is [v2026.12.19](https://github.com/rossmoffat/lconrg/tree/v2026.12.19).
Preserve annual LCOE, dated CPI, tariffs, comparisons, CLI, independent portfolio
batches and provenance. Target GB and Republic of Ireland projects in GBP and EUR
with USD financing. Import external market paths. Simulate asset risks conditionally.
Keep the Python API independent of the application.

| Gate | Required outcome |
| --- | --- |
| [M0](https://github.com/rossmoffat/lconrg/issues/147) | Reproducible dated multi-currency ledgers |
| [M1](https://github.com/rossmoffat/lconrg/issues/154) | Revenue, DCF, returns, indexed and flat break-even prices |
| [M2](https://github.com/rossmoffat/lconrg/issues/160) | Power contracts, storage schedules and concession settlements |
| [M3](https://github.com/rossmoffat/lconrg/issues/167) | Construction, jurisdictional tax, debt, hedges and waterfalls |
| [M4](https://github.com/rossmoffat/lconrg/issues/172) | Constrained sizing, covenants, defaults and frozen terms |
| [M5](https://github.com/rossmoffat/lconrg/issues/177) | Reproducible conditional risk and failure accounting |
| [M6](https://github.com/rossmoffat/lconrg/issues/182) | Feasible rolling dispatch and storage optimisation |
| [M7](https://github.com/rossmoffat/lconrg/issues/186) | Consolidation, ownership and joint portfolio stress |
| [M8](https://github.com/rossmoffat/lconrg/issues/191) | Independent technical validation of documented coverage, compatibility and limitations |
| [M9](https://github.com/rossmoffat/lconrg/issues/195) | Studio workflows reconciled to public APIs |

Defer Studio features through M8. Maintain security, compatibility and regression
coverage throughout. Track financial conventions in docs/architecture and case
evidence in docs/validation as decisions are made.

M0 records the existing [ledger and pricing conventions](ledger-conventions.rst)
and their regression coverage in [#138](https://github.com/rossmoffat/lconrg/issues/138).
The [versioned project format](architecture/project-case.rst) and dated annual
adapter are tracked in [#139](https://github.com/rossmoffat/lconrg/issues/139).
The [annual cost and generation ledger](ledger-conventions.rst#annual-cashflows-without-lcoe)
is tracked in [#140](https://github.com/rossmoffat/lconrg/issues/140).
The [monthly cash periods and dated discounting conventions](architecture/monthly-cash-periods.rst)
are tracked in [#141](https://github.com/rossmoffat/lconrg/issues/141).

[Dated FX quotes and currency valuation](architecture/dated-fx.rst) are tracked
in [#142](https://github.com/rossmoffat/lconrg/issues/142).

[Currency-specific CPI and hurdle curves](architecture/currency-curves.rst)
and payment-date valuation are tracked in [#143](https://github.com/rossmoffat/lconrg/issues/143).

[Dated cash reconciliation](architecture/cash-reconciliation.rst) by entity,
account and currency is tracked in [#144](https://github.com/rossmoffat/lconrg/issues/144).

[Offline calculation replay](architecture/calculation-replay.rst) of saved LCOE cases
and portfolios is tracked in [#145](https://github.com/rossmoffat/lconrg/issues/145).

[International reference cases](international-reference-cases.rst) for
[#146](https://github.com/rossmoffat/lconrg/issues/146) reconcile synthetic GB wind
and Irish infrastructure costs and USD flows against independently derived totals.

[Annual pre-tax project cash flows](reference.rst#annual-pre-tax-project-cash-flow) for [#149](https://github.com/rossmoffat/lconrg/issues/149) reconcile GBP and EUR examples from annual revenue, operating outlays, investment and residual receipts.

[Project returns and payback](reference.rst#project-returns-and-payback) for
[#150](https://github.com/rossmoffat/lconrg/issues/150) document periodic and
dated IRR diagnostics, observed recovery and levelised margin.

[Annual project break-even tariffs](reference.rst#annual-project-break-even-tariffs) for
[#151](https://github.com/rossmoffat/lconrg/issues/151) offset non-energy receipts
and reconcile both flat and index-linked prices to zero NPV.

[Annual DCF comparisons and sensitivity](reference.rst#annual-dcf-comparisons-and-sensitivity)
for [#152](https://github.com/rossmoffat/lconrg/issues/152) cover comparable
NPV deltas, one-way and two-way schedule sweeps and a zero-NPV switching factor.

[Annual project break-even capacity rates](reference.rst#annual-project-break-even-capacity-rates)
for [#210](https://github.com/rossmoffat/lconrg/issues/210) recover the full
project PV shortfall over paid, de-rated capacity in the contract term and
reconcile both flat and index-linked rates to zero annual DCF NPV.

The M1 delivery sequence also includes [annual cash-flow and hurdle basis
validation](https://github.com/rossmoffat/lconrg/issues/214),
[one annual cost schedule for LCOE and project DCF](https://github.com/rossmoffat/lconrg/issues/215)
and [explicit LCOE calculation status](https://github.com/rossmoffat/lconrg/issues/216).
[The M1 tracker](https://github.com/rossmoffat/lconrg/issues/154) records their
acceptance criteria.

The [shared annual cost reference](reference.rst#shared-annual-costs-for-lcoe-and-project-dcf)
for #215 reconciles the same underlying payments and net output through GBP
LCOE and GBP and EUR project DCF, with separate valuation conventions and
explicit FX factors.

[M2 metered settlement and reference cases](architecture/metered-settlement.rst)
for [#155](https://github.com/rossmoffat/lconrg/issues/155) cover GB and Irish
short and long local days, UTC observations and delayed monthly cash.

The [named capacity walkthrough](cli-and-json.rst#named-capacity-measures)
for [#232](https://github.com/rossmoffat/lconrg/issues/232) values named annual
receipts and quotes flat or indexed replacements against explicit or
calculated billed kW. It captures the full measure request and result for
offline replay. The worked CCGT and synthetic shortfall have separate
arithmetic controls.

The [dated capacity reference](reference.rst#dated-capacity-break-even)
for [#271](https://github.com/rossmoffat/lconrg/issues/271) prices a named
service window on exact settlement dates and preserves receipts for
other service periods even when they settle on the same dates.

The [project NPV refresh walkthrough](project-npv-refresh.rst) covers the
comparison slices of [#233](https://github.com/rossmoffat/lconrg/issues/233). It
compares project NPV, LCOE and named capacity quotes using source-relative
overrides or complete manifests and records the fuel and capex controls.


[Power contract settlement](architecture/power-contracts.rst) for [#156](https://github.com/rossmoffat/lconrg/issues/156)
reconciles physical PPAs, two-way differences and merchant sales through
accrual and cash, including the documented GB and Irish rule coverage.


[Concession settlement](architecture/concessions.rst) for [#157](https://github.com/rossmoffat/lconrg/issues/157)
reconciles availability and throughput payments, deductions and minimum
billing for a dated water-service concession.


[External generation and storage schedules](architecture/generation-schedules.rst)
for [#158](https://github.com/rossmoffat/lconrg/issues/158) reconcile AC flows,
thermal fuel and emissions, storage losses and shared-connection export cash.

M3 starts with [construction sources and uses](architecture/construction.rst)
for [#161](https://github.com/rossmoffat/lconrg/issues/161). The example
compares equity-first and proportional draws through delayed commissioning.

[Construction and term debt](architecture/debt.rst) for
[#162](https://github.com/rossmoffat/lconrg/issues/162) schedules fixed and
floating facilities, fees and conversion. It reconciles linear, annuity
and bullet repayments, voluntary prepayment and refinancing to the
project cash ledger.

The [standalone UK corporation tax schedule](architecture/uk-tax.rst) is the
draft delivery for [#163](https://github.com/rossmoffat/lconrg/issues/163). It
reconciles allowance pools, trade losses, evidenced interest restrictions
and CT payments through separate actual and unlevered cases. It also
reconciles VAT and withholding cash to supplied source postings. Specialist review is required
before #163 acceptance.

The [Irish tax schedule](architecture/irish-tax.rst) is the candidate for
[#164](https://github.com/rossmoffat/lconrg/issues/164). It covers the documented
2025–26 Irish trade, ordinary plant allowances, payment and ancillary profiles. Independent Irish
specialist review of the calculations remains a condition of acceptance.

[Cross-border debt service](architecture/cross-border.rst) for
[#165](https://github.com/rossmoffat/lconrg/issues/165) applies supplied
hedges and cash restrictions to a funded project before sizing. It keeps
noncash debt translation separate from settlement and distributions.

The [M3 project-company waterfall](architecture/project-waterfall.rst) for
[#166](https://github.com/rossmoffat/lconrg/issues/166) reconciles dated
operating cash, facility priorities, reserves, shortfalls and permitted
distributions for a single entity and currency.

### Proposed M3 acceptance amendment

The roadmap owner may accept the documented component scope in
[#167](https://github.com/rossmoffat/lconrg/issues/167) after reviewing the
independent technical reconciliations, compatibility, performance and CI
evidence, and resolving any material technical findings. The scope covers the
single-company, functional-currency waterfall and the separately reconciled
construction, tax, debt and cross-border schedules. Integrated cross-border
post-default reconciliation remains outside the documented M3 scope.

The existing standalone UK and Republic of Ireland tax schedules in
[#163](https://github.com/rossmoffat/lconrg/issues/163) and
[#164](https://github.com/rossmoffat/lconrg/issues/164) are technically tested
within their documented scope. Independent human specialist assurance for both
jurisdictions remains unverified and is an explicit limitation on M3 acceptance.
Record that limitation with the owner's technical acceptance decision.

Carry the outstanding specialist evidence for both schedules into the existing
country coverage review in [#188](https://github.com/rossmoffat/lconrg/issues/188).
Independently substantiated specialist sign-off remains mandatory before
assured or production tax use. Record the reviewed revision, covered rules and
effective dates, independent reconciliations, tolerances, exclusions and
resolution of material findings. The M8 assurance conditions continue to apply.

This amendment takes effect only after the owner explicitly approves and
records the revised gate in #167. M3 technical acceptance requires a separate
owner decision on that tracker.

### M4 financing measures

[Financing coverage and equity returns](architecture/financing-returns.rst)
for [#168](https://github.com/rossmoffat/lconrg/issues/168) supplies a Python
workbook check for contractual terms and signed equity cash.
[Annual debt sizing and sculpting](architecture/debt-sizing.rst) for
[#169](https://github.com/rossmoffat/lconrg/issues/169) covers fixed-rate sizing,
annual service constraints and bounded cash feedback.

[Covenants and economic debt workout](architecture/debt-workout.rst) for
[#170](https://github.com/rossmoffat/lconrg/issues/170) reconciles a cure,
senior sweep, payment default, write-down and recoveries for one company
and currency.

[Frozen financing stress replay](architecture/frozen-financing.rst) for
[#171](https://github.com/rossmoffat/lconrg/issues/171) saves the committed
terms and replays production, operating FX and coupon shocks through
the same covenant, reserve, sweep and economic default rules.

### M5 external market paths

[External joint market paths](architecture/market-paths.rst) for #173
import weighted ensembles and named stresses with their source conventions
and exact inputs for offline replay.

[Conditional asset risk](architecture/asset-risk.rst) for #174 defines
explicit period-level marginals, latent dependence and persistence while
preserving the supplied market path. The example exercises deterministic
weather output, seed provenance and residual scope. #175 covers financed
simulation execution and replay.

[Seeded financed simulation](architecture/financed-simulation.rst) for #175
runs Monte Carlo and Latin hypercube conditional draws through the frozen
financing calculation. It retains weighted and unweighted paths, supports
single-draw replay and separates calculation failures from economic defaults.

[Conditional risk reporting](architecture/conditional-risk-report.rst) for
[#176](https://github.com/rossmoffat/lconrg/issues/176) summarizes weighted
returns, financing events and lender loss. It preserves failed mass in
the unconditional event bounds and labels estimates by their measured
denominators.

The M6 [rolling dispatch boundary](architecture/rolling-dispatch.rst) for
[#178](https://github.com/rossmoffat/lconrg/issues/178) uses publication-time
forecasts and carries state across decisions. It records the separate
perfect-foresight benchmark and local solver termination.

[Thermal unit commitment](architecture/thermal-dispatch.rst) for
[#179](https://github.com/rossmoffat/lconrg/issues/179) adds an exact
piecewise fuel curve, emissions costing and elapsed-time operating constraints
to the rolling and separately labelled hindsight APIs.

[Battery dispatch](architecture/battery-dispatch.rst) for
[#180](https://github.com/rossmoffat/lconrg/issues/180) tracks stored energy,
usable capacity and fixed reserve and maintenance commitments across rolling
windows. It distinguishes terminal inventory value from settled cash.

[Hybrid dispatch and settlement](architecture/hybrid-dispatch.rst) for
[#181](https://github.com/rossmoffat/lconrg/issues/181) adds the
renewable-first shared connection, direct renewable contract eligibility and
validated precomputed flows. The reference compares the same rolling and
precomputed price paths and replays their monthly cash under M5. The next
roadmap decision is the independent [M6 gate](https://github.com/rossmoffat/lconrg/issues/182)
after delivery.

[Group ownership and funding](architecture/group-funding.rst) for
[#183](https://github.com/rossmoffat/lconrg/issues/183) records dated
economic interests and control, legal-entity accounts, native-currency
borrowings, intercompany settlements and restricted cash. It provides
paired cash legs for the separate translation and consolidation task
[#184](https://github.com/rossmoffat/lconrg/issues/184).

[Group cash consolidation](architecture/consolidation.rst) for
[#184](https://github.com/rossmoffat/lconrg/issues/184) translates the
controlled perimeter at exact settlement and closing rates. It reconciles
cash FX, external withholding, intercompany eliminations, economic
attribution and native-account repatriation limits through the public
Python API.

[Financed international portfolio stress](architecture/portfolio-stress.rst)
for [#185](https://github.com/rossmoffat/lconrg/issues/185) sizes an
integrated ring-fenced GB and Irish base with USD debt. It replays frozen
debt and forwards on shared FX paths under common and independent project
shocks, preserving local cash restrictions and measuring group DSCR,
contractual default and paid equity cash within each draw. The next
decision after delivery is the [M7 gate](https://github.com/rossmoffat/lconrg/issues/186).

[Independent energy and contract references](energy-validation.md) for
[#187](https://github.com/rossmoffat/lconrg/issues/187) record the supported
technical calculations, material comparator differences and validation
limits for M8.

### M8 technical validation scope

On 27 December 2026 at 22:53 UK time, the roadmap owner approved technical
validation only for [#188](https://github.com/rossmoffat/lconrg/issues/188)
and the forward [M8 acceptance scope](https://github.com/rossmoffat/lconrg/issues/191).
M8 requires independently reproduced technical evidence for the documented
model coverage, reconciliation of material differences, compatibility and
performance evidence, and explicit exclusions. Final M8 acceptance remains
a separate decision after its delivery issues are complete.

The [component validation register](finance-coverage-validation.md) records
the checked scenarios and the deferred specialist work in
[#308](https://github.com/rossmoffat/lconrg/issues/308). That work is outside
the M8 delivery gate. Legal interpretation, production tax use, lender
suitability and statutory reporting remain unverified. Claims in those areas
require separate, substantiated specialist review. The recorded
[M3 decision](https://github.com/rossmoffat/lconrg/issues/167#issuecomment-7961765376)
and [M7 decision](https://github.com/rossmoffat/lconrg/issues/186#issuecomment-8125274189)
retain their respective technical scopes and exclusions.

The [assurance and limitations register](assurance.rst) for
[#190](https://github.com/rossmoffat/lconrg/issues/190) ties the M0–M8
technical claims to their frozen evidence and records the prerequisites
for an M9 readiness review.

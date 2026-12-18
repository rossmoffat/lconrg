# LCONRG pricing and valuation implementation plan

Use one reviewable branch and PR per stage, based on master after its dependencies merge. User approval is required for merging or release.

| Stage | Scope | Exit criteria |
|---|---|---|
| 1. [#116](https://github.com/rossmoffat/lconrg/issues/116), CLI clarity | Distinguish indexed and flat nominal tariffs, show the effective discount rate and discount year, and suppress both headline and component deltas when the basis cannot be compared. Keep the calculation and machine output unchanged. | Worked example: £100 indexed versus £102.97 flat, same £178.33 cost PV. DESNZ regression; nominal input and differing dates; mixed and compatible comparisons. |
| 2. [#122](https://github.com/rossmoffat/lconrg/issues/122), input ownership | Introduce explicit price basis/date metadata attached to each cost source. Resolve CSV prices from their own declarations only; plant assumptions use their local defaults or field overrides. Put a rate and convention alongside each plant with optional common-rate benchmark; keep one portfolio valuation date and one explicitly chosen reporting basis. | Prove precedence with conflicting CSV, plant and portfolio metadata; test rate fallback, explicit benchmark and differing valuation dates. Existing year-only cases still use the legacy adapter. |
| 3. [#123](https://github.com/rossmoffat/lconrg/issues/123), inflation and period dates | Add dated index and cash-flow timing as opt-in. Separate versioned/pinnable ONS monthly CPI actuals from a flat or scheduled forecast. Define the splice, monthly compounding, valuation timing, fiscal-year labelling and stub policy before changing engine calculations. Reject gaps and inconsistent dates explicitly. | Pin the CPI fixture; hand-reconcile rebasing, the actual/forecast boundary and March/December year ends including a leap-year stub. No network-dependent tests. |
| 4. Finish [#116](https://github.com/rossmoffat/lconrg/issues/116), both tariffs | Normalize the monetary ledger once. Using the same cost PV and generation profile, solve separately for a unit tariff held flat in cash and a tariff indexed from an explicit reporting price date. Publish additive results with dated provenance and share comparison rules across API, CLI and Studio. | Reconcile real and nominal cost and revenue PVs under consistent assumptions, cover already-nominal costs and different generation profiles, and verify legacy JSON and DESNZ fixtures. |

## Design boundaries

- Input price dates, the reporting price date, the valuation date and the cash-flow payment dates are distinct. Neither a plant hurdle change nor a new fuel CSV changes the portfolio valuation date.
- A nominal input already in the cash-flow period's pounds must not be inflated again. Do not guess missing metadata or silently use forecast values for historic gaps.
- Stage 1 changes CLI presentation only. Do not close #116 until the dual calculation and Studio exposure are addressed. No default switch, version bump or release is part of this plan.

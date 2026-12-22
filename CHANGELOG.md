# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses calendar versioning.

## Unreleased

## [2026.12.22.1] - 2026-12-22

### Added

- Calculate a cash waterfall for one operating project company in its
  functional currency, including facility service, reserve draws and
  replenishment, arrears and permitted distributions ([#282]).
- Expose the native flat nominal and CPI-linked energy tariffs, reporting
  price month and annualised fixed cost on calculated LCOE rows in dated
  asset reviews. Signed cost components retain their flat nominal basis
  ([#284]).

The asset review remains pre-tax and unlevered. M3 acceptance and the UK
capacity template remain tracked in [#167] and [#249]. See the
[release notes](.github/releases/2026.12.22.1.md) for setup and replay.

[#167]: https://github.com/rossmoffat/lconrg/issues/167
[#249]: https://github.com/rossmoffat/lconrg/issues/249
[#282]: https://github.com/rossmoffat/lconrg/pull/282
[#284]: https://github.com/rossmoffat/lconrg/pull/284

## [2026.12.22] - 2026-12-22

### Added

- Preview, execute, audit and replay independent dated GBP asset reviews in
  the CLI and Python API. The synthetic CCGT and wind example compares
  central and high-gas markets, a delayed CCGT and an optional common
  hurdle. It calculates 30 measures and explains six skips.
- Compose a case from reusable plant, scenario, finance, market and receipt
  files. Local Draft 7 JSON schemas and VS Code associations provide
  autocomplete and structural validation for reusable and existing formats.
- Share normalized dated costs across LCOE and project DCF. Audit the
  effective market and cost price bases, and supply named gross revenue
  or signed net market profit with fuel and emissions accounted for once.
- Apply real or nominal hurdles to dated GBP project cash. Quote a flat or
  indexed price for a named capacity stream and service window on exact
  payment dates. Full-precision repricing preserves other receipts.
- Model construction funding, term debt, standalone UK and Irish tax
  schedules, and supplied cross-border debt, hedges and cash restrictions.
  Tax inputs and outputs are scoped as documented and subject to specialist
  review. The integrated waterfall and M3 acceptance are pending.

### Fixed

- Stabilize the Studio import smoke checks around asynchronous reset and
  keyboard reopen.

The dated review is pre-tax and unlevered. Consolidated post-tax review and
the UK default capacity template are outside this release. For setup and
replay instructions, see the [release notes](.github/releases/2026.12.22.md).

## [2026.12.20] - 2026-12-20

### Added

- Settle metered volumes to scheduled payment-month cash. The Python API
  and CLI support versioned physical power sales and CfD differences,
  availability and throughput concessions, and externally scheduled
  generation, storage and shared connections.
- Quote flat or indexed replacement rates for a named annual capacity
  contract over a selected paid term. Repricing keeps other receipt streams
  and payments outside the quoted term.
- Compare project NPV, LCOE and named capacity quotes with a second
  manifest or sparse overrides. Export an annual audit CSV and capture
  the input bytes needed to replay the comparison offline.
- Follow the synthetic commercial settlement walkthrough from metered
  quantities and contract adjustments to invoices, payment-month cash
  and annual project receipts.

## [2026.12.19.1] - 2026-12-19

### Added

- Evaluate annual, single-currency, pre-tax and unlevered project cash flows
  with supplied operating receipts and costs. Inspect NPV, returns, payback
  and the corresponding diagnostics in Python. Compare compatible scenarios
  with sensitivity and switching-value calculations.
- Opt into annual project DCF in Python and CLI portfolio batches. Use one
  annual cost schedule for LCOE and project DCF in shared-cost cases, including
  lifecycle costs and signed residual value. A valid DCF-only case can report
  NPV with no LCOE. The portfolio status distinguishes that result, unavailable
  LCOE and a calculated zero.
- In Python, solve flat and indexed break-even energy prices per net MWh or
  capacity prices per eligible billed kW-year while retaining the other
  receipt streams. Annual DCF validates compatible real and nominal bases
  when declared.
- Capture and replay supported LCOE and annual portfolio DCF calculations
  offline. Standalone dated cash-flow tools reconcile payments by account
  and currency and use supplied CPI and FX curves where applicable. Annual
  project DCF uses its supplied cash flows and hurdle. Debt, tax, equity
  returns and within-year settlement are outside its scope.

### Fixed

- Reject break-even energy quotes that cannot reprice the combined annual
  cash flows to zero NPV within tolerance, including when rounding absorbs
  the energy receipt.

## [2026.12.19] - 2026-12-19

### Added

- Run named cases with shared financial assumptions and market curves using
  `lconrg portfolio` or `calculate_portfolio`. Inspect effective hurdle and
  input sources, and export combined annual ledgers and dated CPI audits.

## [2026.12.18] - 2026-12-18

### Added

- Specify price bases by cost and market source, choose plant or shared
  hurdles, and value annual fiscal periods using monthly actual and forecast
  CPI. Export cost-line inflation factors with `--inflation-audit-csv`.
- Read flat nominal and inflation-linked break-even tariffs for indexed
  cases. Compare evaluated cases with `compare_results`, inspect financial
  terms with `describe_finance` and reconcile annualised fixed costs with
  `annualised_fixed_cost_breakdown`.
- Studio can inspect a historical Brief without recalculating it and open
  its archived inputs as a separate draft.

### Fixed

- A cost-specific year takes precedence over the plant default price month.
  An explicit month on that field still wins.
- Focus includes stub fractions when splitting fixed costs. Focus and Brief
  show the selected hurdle, its basis and the actual valuation date.
- CLI and Studio withhold incompatible deltas. Dispatch comparisons require
  matching delivery intervals, including first-period stubs. Different source
  dates alone no longer prevent comparison after conversion to the same basis.
- Stage ledger and audit exports together and refuse existing destinations.

### Removed

- **Breaking (Python only):** Removed the deprecated `lconrg.lconrg.Plant`
  and `present_value_factor`. Use `PlantSpec`, `Scenario`, and
  `FinancialAssumptions` with `lconrg.calculate_lcoe`. Convert kGBP inputs
  to GBP (×1,000), trim annual profiles to the operating years, and read cost,
  generation and discount factors from `result.annual_cashflows` (GBP and
  net MWh). The `result.lcoe_gbp_per_mwh` field replaces `lcoe_gbp_mwh`.
  Existing case JSON and CLI usage are unchanged, including
  `variable_opex_gbp_per_hour`.

## [2026.12.14] - 2026-12-14

### Added

- Parse case JSON directly from text through the public Python API, with an
  explicit resolver for referenced market forecasts. Document the public
  validation helpers and field metadata used by Studio.

### Fixed

- Report malformed whole-life cost schedules with the offending field name
  instead of a traceback in the CLI.
- Reject ledgers spanning more than 1,000 years before allocating annual data.

### Studio (repository app)

- Move the opt-in Streamlit app into its own workspace member while keeping
  the existing launch command and Classic default.
- Improve Focus editing, Matrix comparisons, portfolio imports and frozen
  Briefs. Studio and the DESNZ sample files are not included in the PyPI wheel.

## [2026.12.11]

### Added

- Reuse annual fuel, carbon and CO₂ transport and storage prices from a market
  CSV in Python, CLI JSON cases and Streamlit. Each forecast declares one
  monetary basis and can cover plants with different operating years.

### Changed

- lconrg now supports pandas 3 as well as pandas 2.2 and later. CI tests
  both. Results are unchanged.
- Development: mypy 2 and pandas-stubs 3 for type checking.

## [2026.12.10] - 2026-12-10

**Breaking:** the package is now published on PyPI as `lconrg-uk`. Install
it with `pip install lconrg-uk`. It still imports as `lconrg` and the
command is still `lconrg`. Releases up to 2024.5.26 remain on PyPI as
`lconrg`, which is no longer updated.

### Removed

- **Breaking:** Python 3.9 and 3.10 are no longer supported. lconrg now
  requires Python 3.11, 3.12 or 3.13. Users on older Python versions can
  keep using `pip install "lconrg==2024.5.26"`.
- Build artifacts (`dist/`) and coverage data (`.coverage`) are no longer
  tracked in git.

### Deprecated

- `lconrg.lconrg.Plant` and `present_value_factor` now emit a
  `DeprecationWarning` and will be removed in a future major release. Use
  `calculate_lcoe` with `PlantSpec`, `Scenario` and `FinancialAssumptions`.
  The README shows how to migrate.

### Added

- The CLI report shows each case's annualised capital + fixed O&M in
  £/kW-year, and both the CLI and the Streamlit app show a note when a case
  uses a negative fuel, carbon or CO₂ transport and storage price in any
  year.

### Changed

- **Breaking:** `LCOEResult.annualized_fixed_cost_gbp_per_kw_year` and the
  matching CLI JSON key are renamed `annualised_fixed_cost_gbp_per_kw_year`.
- The CLI wizard and the Streamlit app now accept years from 1800 to 2400
  in every year input (`lconrg.scenario.MIN_YEAR` and `MAX_YEAR`). Before,
  the limits varied: the wizard allowed 1800–2500 for the first operating
  year and 1–9999 for capital years and the discount base year; the app
  allowed 1900–2300 for the first operating year, 1–9999 for whole-life
  cost years and had no limit on the price base year. The calculation
  itself still accepts any year.
- The CLI and the app share one set of cost labels, so the CLI now shows
  "CO₂ transport and storage" in place of "CO₂ transport & storage".
- The Streamlit annual capital editor starts from the schedule currently
  applied, not the default schedule.
- lconrg now requires numpy 2 and pandas 2, and the Streamlit app requires
  Streamlit 1.50 or later. Results are unchanged.
- Development: ruff replaces flake8, black and their plugins for linting
  and formatting, and CI now runs a lint job.
- Development: mypy settings moved into `pyproject.toml`, the code
  type-checks cleanly, and CI now runs a type-check job.
- CI: runs on pull requests, merges coverage into the test workflow,
  requires 70% coverage, adds a weekly dependency audit and Dependabot,
  and pins every GitHub Action to a commit SHA.
- Releases: the release workflow checks that the tag matches the project
  version, runs the full test suite, and publishes to PyPI with trusted
  publishing from a protected `pypi` environment instead of an API token.

### Documentation

- The annualised £/kW-year result is now labelled "annualised capital +
  fixed O&M" in the docstrings, README and methodology, which state the
  costs it excludes. Its value is unchanged.
- User-facing text uses British spelling throughout ("annualised",
  "behaviour", "Licence").
- The README and methodology note that negative fuel, carbon and CO₂
  transport and storage prices are accepted and can give a negative LCOE.

- Rebuilt the documentation on Sphinx 8 with a quick start, usage guide
  (Python API, CLI reference and Streamlit app), methodology page and an
  API reference covering the scenario API and the legacy `Plant` class.
  The docs dependencies are generated from `uv.lock` and checked in CI.

### Security

- Upgraded locked development and app dependencies with published
  vulnerabilities: filelock 4.4.1, virtualenv 21.17.1 and pillow 13.0.0.
- Replaced the docs requirements, which pinned Jinja2 2.11.3 and other
  releases with published vulnerabilities.
  The library's own dependencies were not affected.

### Fixed

- `Plant` now checks integer availability values, so values such as `5` are
  rejected when the plant is created, and accepts year-by-year availability
  of exactly 0 or 1, which it previously rejected.
- `lconrg wizard` now accepts decimal CO₂ transport and storage prices.
  It previously rejected values such as `20.5` as not an integer.
- The Read the Docs badge in the README now points to the `lconrg` project.

[2026.12.20]: https://github.com/rossmoffat/lconrg/releases/tag/v2026.12.20
[2026.12.19.1]: https://github.com/rossmoffat/lconrg/releases/tag/v2026.12.19.1
[2026.12.19]: https://github.com/rossmoffat/lconrg/releases/tag/v2026.12.19
[2026.12.18]: https://github.com/rossmoffat/lconrg/releases/tag/v2026.12.18
[2026.12.11]: https://github.com/rossmoffat/lconrg/releases/tag/v2026.12.11
[2026.12.10]: https://github.com/rossmoffat/lconrg/releases/tag/2026.12.10

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses calendar versioning.

## Unreleased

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

[2026.12.11]: https://github.com/rossmoffat/lconrg/releases/tag/v2026.12.11
[2026.12.10]: https://github.com/rossmoffat/lconrg/releases/tag/2026.12.10

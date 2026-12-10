# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses calendar versioning.

## Unreleased

### Removed

- **Breaking:** Python 3.9 and 3.10 are no longer supported. lconrg now
  requires Python 3.11, 3.12 or 3.13. Users on older Python versions can
  keep using release 2024.5.26.

### Changed

- lconrg now requires numpy 2 and pandas 2, and the Streamlit app requires
  Streamlit 1.50 or later. Results are unchanged.
- Development: ruff replaces flake8, black and their plugins for linting
  and formatting, and CI now runs a lint job.
- Development: mypy settings moved into `pyproject.toml`, the code
  type-checks cleanly, and CI now runs a type-check job.

### Fixed

- `lconrg wizard` now accepts decimal CO₂ transport and storage prices.
  It previously rejected values such as `20.5` as not an integer.
- The Read the Docs badge in the README now points to the `lconrg` project.

### Removed

- Build artifacts (`dist/`) and coverage data (`.coverage`) are no longer
  tracked in git.

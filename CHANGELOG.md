# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses calendar versioning.

## Unreleased

### Changed

- Development: ruff replaces flake8, black and their plugins for linting
  and formatting, and CI now runs a lint job.

### Fixed

- The Read the Docs badge in the README now points to the `lconrg` project.

### Removed

- Build artifacts (`dist/`) and coverage data (`.coverage`) are no longer
  tracked in git.

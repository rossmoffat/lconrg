# lconrg remediation plan

An agent can carry out this plan one step at a time. Each step is one
branch and one pull request (PR). The steps follow the repository audit of
2026-12-09 and use the design decisions agreed with the maintainer.

## Agreed design decisions

| Topic | Decision |
|---|---|
| Python support | 3.11–3.13 only. Move to numpy 2 and pandas 2. Users on 3.9 or 3.10 stay on the current release. |
| Legacy `Plant` API | Fix its bugs, emit a `DeprecationWarning`, and remove it in a later major release. Do not remove it in this plan. |
| £/kW-year metric | Keep the calculation unchanged. Relabel and document it as "capital and fixed O&M" only. |
| Lint and format | Replace flake8, black and their plugins with ruff (`ruff check` and `ruff format`). |
| PyPI publishing | Use PyPI trusted publishing (OIDC) from a protected `pypi` GitHub environment. Delete the `PYPI_TOKEN` secret afterwards. |
| Negative prices | Keep accepting them. Document them, and show a note in the CLI and app that does not block the calculation. |
| PR flow | The agent opens one small PR per step from the latest `master`. The agent fixes CI failures and review comments. The maintainer reviews and merges. |

Change any of these only after the maintainer agrees.

## How to work through the plan

1. **One step means one branch and one PR.**
   - Start each step from an up-to-date `master` (`git fetch origin master && git checkout -B <branch> origin/master`).
   - Name the branch `<type>/<nn>-<slug>`, for example `chore/01-repo-hygiene`. If your environment requires a particular branch name, use that name instead and give the step number in the PR title.
2. **Do not start a step until the steps it depends on are merged into `master`.** The dependency column below gives the order. Steps that do not depend on each other may be open at the same time.
3. **PR title format:** `[NN] <type>: <summary>`, for example `[03] build: support Python 3.11–3.13 with numpy 2 / pandas 2`.
4. **PR description:**
   - **Summary:** what changed and why, with a link to the step in this plan.
   - **User-visible changes:** any change to results, the CLI, the app or the API. Write "None" if there are none.
   - **Testing:** the commands you ran and their results.
   - **Follow-ups:** anything deferred.
5. **A step is done when:**
   - Every CI check is green.
   - `uv run --locked pytest` passes locally on all supported Python versions.
   - From step 02 onward, lint passes. From step 04 onward, mypy also passes.
   - The step's own acceptance criteria are met.
   - The PR is open and ready for review.
6. **Before merge:**
   - Answer every review comment, either with a change or with a reply.
   - Never skip or weaken a test to get CI green.
   - Never force-push a branch that someone else has commented on. Push new commits on top instead.
   - The maintainer squash-merges.
7. **Numbers must not change unless a step says they may.** The golden tests from step 01 are the reference. If a step changes a number those tests check, stop and ask the maintainer.
8. **Record user-visible changes in `CHANGELOG.md`** (created in step 00) under `## Unreleased`.
9. **Watch the PR until it merges, then start the next step from the new `master`.**

## Step overview

| # | Branch | Depends on | Summary |
|---|---|---|---|
| 00 | `chore/00-repo-hygiene` | none | Remove build output from git, add a changelog, fix small README and docs errors |
| 01 | `test/01-golden-results` | 00 | Record current results as regression tests before any upgrade |
| 02 | `ci/02-ruff` | 00 | Replace the flake8 and black setup with ruff, and add a lint job to CI |
| 03 | `build/03-python-311-313` | 01, 02 | Move to Python 3.11–3.13 with numpy 2, pandas 2 and current Streamlit |
| 04 | `types/04-mypy-clean` | 03 | Fix the mypy errors, make the configuration stricter, and add a type-check job to CI |
| 05 | `ci/05-harden-workflows` | 04 | Run CI on pull requests, pin actions, set a higher coverage minimum, add Dependabot and a weekly vulnerability scan |
| 06 | `ci/06-trusted-publishing` | 05 | Rebuild the release workflow to use trusted publishing |
| 07 | `docs/07-docs-rebuild` | 03 | Rebuild the docs dependencies and document the current API |
| 08 | `refactor/08-deprecate-plant` | 04 | Fix the legacy `Plant` checks, deprecate the class, and test it more |
| 09 | `docs/09-metric-and-prices` | 04 | Relabel the £/kW-year figure and document negative prices |
| 10 | `refactor/10-consistency` | 04, 09 | Split `_build_ledger`, share year limits and cost labels, fix the app's capital editor, tidy small code issues |
| 11 | `release/11-next-release` | all | Bump the version, finish the changelog, hand over to the maintainer for release |

---

## Step 00 — Repository hygiene

**Why:** build files and test output (`dist/*.whl`, `dist/*.tar.gz` and `.coverage`) are committed to git. Running the tests overwrites `.coverage`, which leaves uncommitted changes every time.

**Tasks**
- `git rm -r --cached dist .coverage`, then delete both from the working tree.
- In `.gitignore`:
  - Add `dist/`, `.coverage`, `.coverage.*`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/` and `docs/_build/`.
  - Replace `/dist/release/` with `dist/`.
  - Remove the stray `src/lconrg/Untitled-1.py` line.
- `README.rst`: fix the Read the Docs badge, which points to project `lcorng`; it should be `lconrg`.
- `docs/conf.py`: change the copyright to `2022–2026`.
- Create `CHANGELOG.md` in Keep a Changelog format, with an `## Unreleased` section.

**Acceptance criteria**
- `git ls-files dist .coverage` prints nothing.
- After `uv run --locked pytest --cov`, `git status` is clean.

---

## Step 01 — Golden-result regression tests

**Why:** steps 03 to 10 upgrade numpy and pandas and refactor code. Small numeric drift must be caught.

**Tasks**
- Add `tests/test_golden.py`. Build about 6 fixed cases that cover:
  - The CLI example case (`cli._example()`).
  - Year-by-year profiles for load, fuel and carbon.
  - Inflation with a real discount rate and `price_basis_overrides`.
  - Whole-life costs: maintenance, decommissioning and residual value.
  - A sparse capital schedule with spend during operation.
  - Legacy `Plant.calculate_lcoe` and `Plant.calculate_annual_lcoe`, using the existing fixture from `tests/test_lconrg.py`.
- For each case, check against hard-coded expected values:
  - `lcoe_gbp_per_mwh`.
  - Every `cost_breakdown_gbp_per_mwh` item.
  - `annualised_fixed_cost_gbp_per_kw_year`.
  - The total of `discounted_cost_gbp` and `discounted_generation_mwh`.
  - 2–3 sample values from `annual_lcoe_gbp_per_mwh`.
- Use `pytest.approx(rel=1e-9)`.
- Take the expected values from the **current** `master` on Python 3.9. Record the exact command used to produce them in the test module's docstring.
- Also check that `lconrg run <example.json> --json` output is identical (`tests/test_cli.py`).

**Acceptance criteria:** the new tests pass on Python 3.9 and 3.10 with the current lockfile.

---

## Step 02 — Replace flake8 and black with ruff

**Why:** flake8 crashes at startup because `flake8-import-order` needs `pkg_resources`. This breaks the nox lint session and the pre-commit hook.

**Tasks**
- In `pyproject.toml`, replace the `lint` dependency group with `ruff` (pin the current minor version).
- Add `[tool.ruff]` settings: `line-length = 88`, and `target-version = "py39"` for now (step 03 changes it).
- In `[tool.ruff.lint]`, select rules equivalent to the current flake8 setup:
  - `E`, `W`, `F` (pycodestyle and pyflakes).
  - `I` (import order; set `known-first-party = ["lconrg"]`).
  - `B` (bugbear) and `S` (bandit).
  - `ANN` (annotations) and `D` (docstrings, with the numpy convention).
  - `C90` (complexity), with `max-complexity = 10`.
  - Do not add `UP` yet; step 03 adds it.
- Per-file ignores:
  - `tests/*`: `S101`, `ANN`, `D`.
  - `src/conftest.py`: `D100`.
- Remove `.flake8` and `.darglint`. Leave a TODO in the PR description to consider ruff's `DOC` rules later.
- Run `ruff format` over everything. Black-compatible formatting should produce a small diff. Put the formatting in a **separate commit** from the rule fixes so reviewers can skip it.
- Fix the remaining lint findings. Use `# noqa: <code>` only with a short reason.
- `.pre-commit-config.yaml`:
  - Upgrade `pre-commit-hooks` to its current release.
  - Replace the local black and flake8 hooks with `astral-sh/ruff-pre-commit` (`ruff-check --fix` and `ruff-format`).
- `noxfile.py`:
  - The `lint` session runs `ruff check` and `ruff format --check`.
  - Delete the `black` session and add a `format` session that runs `ruff format`.
- CI: add a `lint` job to `.github/workflows/tests.yml` that runs `uv run --locked --group lint ruff check .` and `ruff format --check .`.
- `README.rst`: update the Development section.

**Acceptance criteria:** the lint job is green, `pre-commit run --all-files` passes, and the golden tests are unchanged.

---

## Step 03 — Python 3.11–3.13, numpy 2, pandas 2

**Why:** Python 3.9 and 3.10 are both past end of life.

**Tasks**
- In `pyproject.toml`:
  - `requires-python = ">=3.11,<3.14"`.
  - `numpy>=2.0,<3` and `pandas>=2.2,<3`.
  - Widen the other ranges to current versions: click, rich, pytest (to 8), pytest-cov, coverage, and `streamlit` (to the current supported line).
  - Remove `pytype`; it is no longer maintained.
- In `noxfile.py`, remove the `pytype` session and use `python=["3.11", "3.12", "3.13"]` for the tests. Other sessions use 3.12.
- Set `.python-version` to `3.12`.
- Run `uv lock` and commit `uv.lock`.
- Fix behaviour that changed in pandas 2 and numpy 2. Expect:
  - Dtype warnings on `.iloc` and `.loc` assignment in `Plant._legacy_cashflows`.
  - `fillna` downcasting warnings.
  - The removed `np.find_common_type` call, which appears in the current test warnings.
  - The `pd.to_datetime(..., format="%Y")` index conversion.
- Make warnings fatal in tests: add `filterwarnings = ["error"]` under `[tool.pytest.ini_options]`. Allow-list only third-party warnings you have checked, each with a comment.
- In the ruff settings, set `target-version = "py311"` and add the `UP` rule set. Apply the autofixes in their own commit: `Union[X, None]` becomes `X | None`, `typing.Mapping` becomes `collections.abc.Mapping`, and so on.
- In `src/lconrg/__init__.py`, replace the no-op `try`/`except ImportError` around the `importlib.metadata` import with a plain import.
- CI matrix: Python `3.11`, `3.12` and `3.13` in `tests.yml`. In the coverage and release workflows, use 3.12 in place of 3.9.
- `README.rst`: update the supported Python versions and the `--python 3.10` instruction.
- `CHANGELOG.md`: note the breaking change ("Drops Python 3.9 and 3.10").

**Acceptance criteria:**
- All tests, including the golden tests from step 01 **with unchanged expected values**, pass on 3.11, 3.12 and 3.13.
- No warnings appear apart from the allow-listed ones.
- If a golden value moves by more than `rel=1e-9`, stop and report it to the maintainer.

---

## Step 04 — Clean mypy and add it to CI

**Why:** mypy currently reports 22 errors, for example `cli.py:186` and `:440`, and `streamlit_app.py:408` and `:451`.

**Tasks**
- Move the mypy settings from `mypy.ini` into `[tool.mypy]` in `pyproject.toml`, and delete `mypy.ini`. Settings:
  - `python_version = "3.11"`.
  - `warn_unused_ignores`, `warn_redundant_casts` and `check_untyped_defs = true`.
  - `disallow_untyped_defs = true` for `lconrg.scenario` and `lconrg.cli`.
  - Keep the legacy module lenient; it is deprecated in step 08.
- Remove the `pandas` `ignore_missing_imports` override. Use current `pandas-stubs` instead.
- Fix the errors:
  - In `cli._show`, give the breakdown a type (`pd.Series[float]`) or cast it to `float`.
  - In `cli.wizard`, give `lifecycle` the type `dict[str, Mapping[int, float]]`, or pass the three fields explicitly.
  - In `streamlit_app.py`, build `finance_options` as a `TypedDict`, or build `FinancialAssumptions` with `dataclasses.replace(...)` in place of `**dict`.
- Add type hints to the untyped helpers in `cli.py` and `streamlit_app.py`.
- CI: add a `typecheck` job that runs `uv run --locked --group quality mypy src streamlit_app.py`.
- `noxfile.py`: `nox.options.sessions` becomes `("lint", "mypy", "tests")`. `safety` moves to the scheduled workflow in step 05.

**Acceptance criteria:** mypy finds 0 errors, the typecheck job is green, and the golden tests are unchanged.

---

## Step 05 — Harden the CI workflows

**Tasks**
- `tests.yml`:
  - Trigger on `push` to `master` and on `pull_request`.
  - Add a top-level `permissions: contents: read`.
  - Add `concurrency`, grouped by ref, with `cancel-in-progress: true`.
- Merge `coverage.yml` into `tests.yml` as a job that runs on 3.12 and uploads to Codecov. Delete `coverage.yml`.
- Pin every third-party action to a full commit SHA, with the version as a trailing comment. Update `setup-uv` to its current major version and pin a current uv version.
- Set `[tool.coverage.report] fail_under = 70`. Coverage is currently 74%; step 08 raises it further.
- Add `.github/dependabot.yml`:
  - `github-actions`, weekly.
  - `uv`, weekly, grouping minor and patch updates.
- Add `.github/workflows/audit.yml`. It runs weekly and on manual trigger (`workflow_dispatch`), and runs `uv run --locked --group quality pip-audit --local`. Failures show in the Actions tab.
- Hand the maintainer this follow-up to do themselves: add branch protection on `master`, requiring the `tests`, `lint` and `typecheck` checks.

**Acceptance criteria:** the workflows run on a PR, all are green, and every action is pinned by SHA.

---

## Step 06 — Release workflow with trusted publishing

**Tasks**
- Rewrite `.github/workflows/release.yml`. It triggers on `release: published` and has four jobs:
  1. **`verify`:** check that the release tag, without any leading `v`, equals `project.version`. Read the version with `uv version --short` or `tomllib`.
  2. **`test`:** run the full Python 3.11–3.13 matrix with `--group app`, plus `lint` and `typecheck`. Reuse `tests.yml` via `workflow_call` so the two workflows cannot drift apart.
  3. **`build`:** run `uv build` and upload `dist/` as an artifact.
  4. **`publish`:**
     - `needs: [verify, test, build]`.
     - `environment: pypi`.
     - `permissions: id-token: write`.
     - Download the artifact and run `uv publish --trusted-publishing always`.
- Remove every mention of `PYPI_TOKEN`.
- Put **maintainer actions** in the PR description. The agent cannot do these:
  1. On pypi.org, go to project `lconrg`, then Publishing, then add a trusted publisher. The owner is `rossmoffat`, the repository is `lconrg`, the workflow is `release.yml` and the environment is `pypi`.
  2. In the GitHub repository, go to Settings, then Environments, and create `pypi` with a required reviewer.
  3. After the first successful release, delete the `PYPI_TOKEN` secret.

**Acceptance criteria:**
- The workflow passes `actionlint`, run locally or as a CI step.
- `verify` fails when the tag and the version differ. Show this with a dry run of the script in the PR description.

---

## Step 07 — Rebuild the docs

**Why:** `docs/requirements.txt` pins Sphinx 2.3.1 and Jinja2 2.11.3, which has published CVEs. The pins do not match `pyproject.toml`, and the API reference covers only the legacy module.

**Tasks**
- Update the `docs` group in `pyproject.toml` to current versions of Sphinx, `sphinx-autodoc-typehints` and `sphinx-rtd-theme`.
- Generate `docs/requirements.txt` from the lockfile with `uv export --locked --no-default-groups --group docs --no-emit-project --output-file docs/requirements.txt`.
- Add a CI step that re-runs the export and fails if the result differs from the committed file.
- `.readthedocs.yml`: use `ubuntu-24.04` and Python `3.12`, and set `fail_on_warning: true` under `sphinx`.
- `docs/conf.py`:
  - Remove `autodoc_mock_imports = ["pandas"]`.
  - Remove `html_static_path` and `templates_path` unless those folders exist.
- Rewrite `docs/reference.rst` to cover:
  - The `lconrg` package API: `PlantSpec`, `Scenario`, `FinancialAssumptions`, `LCOEResult` and `calculate_lcoe`.
  - `lconrg.lconrg.Plant`, marked as deprecated.
- Add `docs/usage.rst`: CLI usage with `sphinx-click` or a hand-written page, the JSON case format, and the Streamlit app.
- Add `docs/methodology.rst`, based on the README's existing notes:
  - Discounting convention.
  - Inflation and price basis.
  - How idle-year and capital costs are allocated.
  - The £/kW-year definition, matching step 09.
- Link the new pages from `docs/index.rst`.
- Re-enable the nox `docs` and `xdoctest` sessions, and add a `docs` CI job that runs `sphinx-build -W`.

**Acceptance criteria:**
- `sphinx-build -W docs docs/_build` succeeds.
- The docs CI job is green.
- The Read the Docs build passes on the PR preview, if previews are enabled; otherwise the maintainer checks it after merge.

---

## Step 08 — Fix and deprecate the legacy `Plant` class

**Tasks**
- Fix the checks in `Plant.__init__` (`lconrg.py:95-104`):
  - Use `isinstance(availability, numbers.Real)` in place of `type(x) is float`, so integers are checked too.
  - Use the inclusive range `0 <= x <= 1` for year-by-year availability, to match the single-value check.
  - Remove the TODO. Making later attribute changes safe is out of scope because the class is deprecated; say so in its docstring.
- When `Plant(...)` and `present_value_factor(...)` are called, emit `DeprecationWarning("Plant is deprecated and will be removed in a future major release; use lconrg.calculate_lcoe with PlantSpec/Scenario/FinancialAssumptions.")` with `stacklevel=2`.
- Add a `.. deprecated::` note to the docstrings.
- Use `pytest.warns` or a module-level `filterwarnings` in the legacy tests, so the step 03 "warnings are errors" setting still holds.
- Raise test coverage of `lconrg.py` from 56% to at least 85%. Cover:
  - Tuple and Series profiles in `energy_production_profile`, `fuel_costs_profile`, `carbon_cost_profile` and `variable_cost_profile`.
  - The `TypeError` and `AttributeError` paths.
  - `pd_series_to_daterange_tuple`.
- In the legacy `calculate_lcoe` docstring, explain that `lrmc_*` means capital plus fixed O&M and `srmc_*` means the variable components, and that this differs from the usual economic meaning.
- `README.rst`: retitle "Legacy Plant compatibility" to show it is deprecated. Add a short migration example from `Plant` to `calculate_lcoe`.
- `CHANGELOG.md`: add a Deprecated entry, and a Fixed entry for the availability checks.

**Acceptance criteria:**
- Coverage of `lconrg.py` is at least 85%.
- Golden values are unchanged.
- An integer availability of `5` and a year-by-year availability of `1.0` now behave correctly, each shown by a test.

---

## Step 09 — £/kW-year labelling and negative prices

**Tasks**
- **Leave the calculation unchanged.** (Decision during step 09: rename the field and JSON key from `annualized_…` to `annualised_fixed_cost_gbp_per_kw_year`, with no alias, as a breaking change.)
- Update the `LCOEResult` docstring and `_annualised_fixed_cost` to say the figure is the annualised **capital and fixed O&M** cost. It excludes major maintenance, decommissioning, residual value, variable costs and fuel.
- Change the CLI JSON summary key. Pick one option and state which in the PR:
  - Keep the existing key and add `"annualised_fixed_cost_scope": "capital_and_fixed_opex"`, **or**
  - Leave the key alone and only update the documentation.
- Change every user-facing label (CLI table and footer, Streamlit metric if one is shown, README) to "Annualised capital + fixed O&M (£/kW-year)".
- Negative prices:
  - README: add a short note that negative fuel, carbon and CO₂ storage prices are accepted, because they occur in some markets, and can give a negative LCOE.
  - CLI `_show`: print a dim note when any price input in a case is negative, whether a single value or any year of a profile.
  - Streamlit: show `st.info` in the same situation.
  - No validation changes.
- Tests:
  - The CLI note appears for a negative price and is absent otherwise.
  - The Streamlit `AppTest` shows the info message.
  - Golden values are unchanged.

---

## Step 10 — Consistency clean-up

**Tasks**
- **Shared year limits:**
  - Add `MIN_YEAR = 1800` and `MAX_YEAR = 2400` to `lconrg/scenario.py`.
  - Use them in the CLI wizard (currently 1800–2500, 1–9999 and 1–9999) and in the Streamlit sidebar, capital editor and whole-life editor (currently 1900–2300, 1800–2400 and 1–9999).
  - `scenario._build_ledger` keeps accepting any year; the limits only apply to UI input.
  - Mention the chosen range in the PR so the maintainer can object.
- **Shared cost labels:** move `COST_LABELS` into `lconrg/scenario.py`, or a new `lconrg/labels.py`, and import it in `cli.py` and `streamlit_app.py`. Keep one wording, for example "CO₂ transport & storage".
- **Streamlit annual capital editor:** seed `st.data_editor` from `st.session_state.applied_capital` in place of `DEFAULT_CAPITAL_MILLIONS`, so the annual tab shows the schedule currently applied. Add an `AppTest` that applies a schedule in the "Total and timing" tab and checks the annual tab shows it.
- **Split `scenario._build_ledger`:** its cyclomatic complexity is 23, against ruff's limit of 10. Step 02 allowed it with `# noqa: C901`.
  - Extract private helpers with clear single jobs, for example:
    - `_validate_plant_and_finance`: the capacity, efficiency, lifetime, carbon and discount-rate checks.
    - `_lifecycle_schedules`: collect the whole-life schedules and reject negative amounts.
    - `_operating_costs`: build the profiles, generation, fuel, emissions and cost lines.
    - `_apply_inflation`: check the price bases and overrides, escalate the costs, and convert a real discount rate.
    - `_discount_factors`: compute and check the discount factors.
  - Each helper, and what is left of `_build_ledger`, must score 10 or less. Remove the `noqa` comment.
  - Keep every error message and the ledger columns and their order exactly as they are. Do the split as a pure refactor in its own commit, before the other step 10 changes.
- **Remove duplicated code:** `cost_columns` is computed twice, in `_build_ledger` and `calculate_lcoe`. Compute it once with a small helper.
- `CHANGELOG.md`: note the input limits that changed.

**Acceptance criteria:**
- All tests and golden values are unchanged.
- `ruff check` passes with no `C901` exceptions.
- No labels are defined twice in the codebase.

---

## Step 11 — Prepare the next release

**Tasks**
- **Rename the PyPI distribution to `lconrg-uk`** (decided during step 09: the maintainer can't recover the PyPI account that owns `lconrg`, so a new account publishes under a new name). The import package stays `lconrg` and the CLI command stays `lconrg`.
  - `pyproject.toml`: set `project.name = "lconrg-uk"` and `[tool.uv.build-backend] module-name = "lconrg"`, then relock with `uv lock`.
  - `src/lconrg/__init__.py`: read the version with `version("lconrg-uk")`, not `version(__name__)`.
  - `release.yml`: change the environment URL to `https://pypi.org/project/lconrg-uk/`.
  - README: update the PyPI badge and link, the install command (`pip install lconrg-uk`), and add a note that earlier releases were published as `lconrg`, which stays at 2024.5.26.
  - CHANGELOG: add a **Breaking** entry for the new install name.
  - Check that `uv build` produces `lconrg_uk-*.whl`, and that the installed wheel has `import lconrg` and `lconrg --version` working.
  - **Maintainer actions:** on the new PyPI account, add a *pending* trusted publisher for project `lconrg-uk` (owner rossmoffat, repo lconrg, workflow `release.yml`, environment `pypi`), and delete the old `PYPI_TOKEN` secret.
- Bump `project.version` with the repository's calendar versioning (for example `2026.12.x`), matching the planned release date.
- Finish `CHANGELOG.md`. Collect the Unreleased entries under the new version, and put "Removed: Python 3.9/3.10 support" and "Deprecated: Plant" at the top.
- Run the full local check: `uv run --locked nox`, `uv build`, and install the wheel in a clean Python 3.13 environment. Then smoke-test `lconrg demo` and `python -c "import lconrg; print(lconrg.__version__)"`.
- Open the PR. **The maintainer** merges it, creates the GitHub release with tag equal to the version, and approves the `pypi` environment deployment.

---

## Out of scope

These are deferred and need a new decision with the maintainer:
- Removing `Plant`, which needs a major release.
- Adding whole-life costs to the £/kW metric.
- Rejecting or warning on negative prices in the library itself.
- Ruff's `DOC` docstring-argument rules, which replace darglint.

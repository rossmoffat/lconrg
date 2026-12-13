Levelised Cost of eNeRGy Calculator
===================================

.. image:: https://github.com/rossmoffat/lconrg/workflows/Tests/badge.svg
    :target: https://github.com/rossmoffat/lconrg/actions?workflow=Tests
    :alt: Test Status
.. image:: https://codecov.io/gh/rossmoffat/lconrg/branch/master/graph/badge.svg
    :target: https://codecov.io/gh/rossmoffat/lconrg
    :alt: Code Coverage
.. image:: https://img.shields.io/pypi/v/lconrg-uk.svg
    :target: https://pypi.org/project/lconrg-uk/
    :alt: PyPI
.. image:: https://readthedocs.org/projects/lconrg/badge/
    :target: https://lconrg.readthedocs.io/
    :alt: Read the Docs

This is a python package for calculating the levelised cost of energy for a given set of input parameters.

Installation
------------

In a fresh virtual environment (Python 3.11–3.13), install the current
distribution. Use the environment's Python in the commands below.

.. code-block:: console

   python -m pip install lconrg-uk

The distribution is named ``lconrg-uk``, but both the import and the
command-line tool are named ``lconrg``. Releases up to 2024.5.26 were published
on PyPI as ``lconrg``; that distribution is no longer updated.

The last legacy release required Python 3.9 or 3.10. If your current
environment still uses one of those versions, create a fresh virtual
environment with Python 3.11–3.13 and use the installation command above.
You can leave the old environment intact.

If you are reusing an environment with a supported Python version that
already contains the legacy distribution, uninstall it first:

.. code-block:: console

   python -m pip uninstall lconrg
   python -m pip install lconrg-uk

Both distributions install the same import package. Uninstalling the legacy
distribution after installing its successor can remove files the successor
needs. If both were installed together, uninstall both and reinstall
``lconrg-uk`` in that environment, or start in a fresh virtual environment.

Check that the import and the command-line tool work:

.. code-block:: console

   python -c "import lconrg; print(lconrg.__version__)"
   lconrg --help

Scenario calculator
-------------------

The scenario API keeps plant specifications, operating assumptions and
discounting separate. It returns the annual cashflows, lifetime LCOE,
and a cost breakdown from one calculation.

.. code-block:: python

   from lconrg import FinancialAssumptions, PlantSpec, Scenario, calculate_lcoe

   plant = PlantSpec(
       capacity_mw=700,
       efficiency=0.55,
       start_year=2030,
       lifetime_years=25,
       capital_cost_gbp={2028: 200_000_000, 2029: 280_000_000},
       fixed_opex_gbp=12_000_000,
   )
   result = calculate_lcoe(
       plant, Scenario(load_factor=0.60, fuel_price_gbp_per_mwh=24),
       FinancialAssumptions(base_year=2029, discount_rate=0.08),
   )
   print(result.lcoe_gbp_per_mwh)
   print(result.annual_cashflows)

Dates or integer years can key annual profiles. Operating profiles must cover
each operating year once, while capital schedules can be sparse. Costs and
generation use GBP and MWh. Discounting uses the year difference from the
base year, so earlier years are compounded forward. Annual LCOE is undefined
in years without generation. Capital and idle-year operating costs are
allocated across producing years in proportion to discounted generation.
``annualised_fixed_cost_gbp_per_kw_year`` reports the annualised capital +
fixed O&M (£/kW-year): discounted capital and fixed O&M divided by
discounted capacity-years. It excludes major maintenance, decommissioning,
residual value, variable O&M, fuel, carbon and CO₂ transport and storage.

Negative fuel, carbon and CO₂ transport and storage prices are accepted,
because they occur in some markets, and can give a negative LCOE. The CLI
and the app show a note when a case uses one.

The legacy ``Plant`` class is deprecated; see `Legacy Plant API
(deprecated)`_ for how to migrate.

Development
-----------

Install uv, then run these commands from the repository root:

.. code-block:: console

   uv sync --locked
   uv run --locked pytest

lconrg supports Python 3.11, 3.12 and 3.13. Use
``uv run --locked --python 3.11 pytest`` to test another supported
version. Lint and format with ruff:

.. code-block:: console

   uv run --locked --group lint ruff check .
   uv run --locked --group lint ruff format .

Type-check with mypy:

.. code-block:: console

   uv run --locked --group quality --group app mypy src noxfile.py docs/conf.py streamlit_app.py

Build the documentation with:

.. code-block:: console

   uv run --locked --group docs sphinx-build -W docs docs/_build

``docs/requirements.txt`` is generated for Read the Docs. After changing the
``docs`` group, regenerate it with ``uv export --locked --no-default-groups
--group docs --no-emit-project --output-file docs/requirements.txt``.

Use ``uv run --locked nox --list`` to list the optional lint, format,
type-check, audit and documentation sessions. Install the pre-commit hooks
with ``pre-commit install`` to run ruff on each commit.

Releasing
~~~~~~~~~

Set ``project.version`` in ``pyproject.toml``, merge, then publish a GitHub
release whose tag equals that version (a leading ``v`` is allowed). The
release workflow checks the tag, runs the full test suite and publishes to
PyPI with trusted publishing once a maintainer approves the ``pypi``
environment. No API token is stored in the repository.

Streamlit app
-------------

Run from the repository root:

.. code-block:: console

   uv run --locked --group app streamlit run streamlit_app.py

Start from the example plant, adjust the base and comparison cases, and review
their LCOE and component costs. Download the annual profile template for
year-by-year inputs, or export either scenario's annual cashflows as CSV.

Choose **Try Focus preview** to opt into Studio: load case and market files,
compare technologies, make live scenario and case edits, or freeze a printable
and replayable decision brief. Classic remains the default. See the
`Studio preview guide <docs/studio-preview.md>`_ for the worked example and limits.

Command line
------------

Run these commands from the repository root with uv installed:

.. code-block:: console

   uv run --locked lconrg demo
   uv run --locked lconrg wizard
   uv run --locked lconrg --help

Use the demo to compare the example plant at two fuel prices. Pass
``--fuel-price`` to change the comparison price in GBP/MWh HHV. The wizard
prompts for plant, operating and financial assumptions. Press Enter to
accept each default. For capital spend, enter pairs like
``2027=120, 2029=260, 2030=100`` (amounts in £m), or enter ``none``.
The schedule can include gaps and spending during operation. The discount
base year is a separate input.

For repeatable calculations, write an editable JSON example to a file:

.. code-block:: console

   uv run --locked lconrg example > base.json
   uv run --locked lconrg run base.json --csv base-cashflows.csv

Copy and edit that file to create a second case, then compare both:

.. code-block:: console

   uv run --locked lconrg run base.json --compare alternative.json
   uv run --locked lconrg run base.json --compare alternative.json --json

The JSON input uses the same units as the Python API. Fractions such as
load factor and discount rate are written as decimals. You can replace a
constant operating assumption with a mapping of year to value. Use
``--csv`` to export the annual cashflow ledger for every case in the run.

Several plants can share an annual market forecast. Set
``scenario.market_data_csv`` to a path relative to the JSON case, upload the
CSV in Streamlit, or use ``lconrg.load_market_profile`` in Python. Each case
selects its operating years from the same file. The
`shared forecast example <https://lconrg.readthedocs.io/en/latest/usage.html#shared-market-forecast>`_
covers the CSV headers, price basis, and all three entry points.

Load factor is the share of available hours the plant runs. The model assumes
rated net output whenever the plant runs. For example, at 60% load factor and
90% availability it generates for 54% of the year's hours. Variable O&M is
charged per net MWh generated and is zero in years with no generation. Use
``variable_opex_gbp_per_mwh`` in Python or JSON. If that field is omitted, an
existing case with ``variable_opex_gbp_per_hour`` is converted by dividing
the hourly rate by rated net capacity in MW.


Government sample data
----------------------

The repository includes `UK electricity generation cost samples <samples/desnz/README.md>`_
from the 2020, 2023 and 2025 editions, with runnable JSON cases, CSV data
and source references. Use the sample guide for CLI, Python and Studio examples.

Legacy Plant API (deprecated)
-----------------------------

``lconrg.lconrg.Plant`` and ``present_value_factor`` are deprecated and emit a
``DeprecationWarning``. They will be removed in a future major release.
Existing callers can use ``Plant.calculate_scenario`` to reuse their plant
inputs while they migrate. To move to the scenario API, convert kGBP inputs
to GBP and the dates to years:

.. code-block:: python

   # Before
   plant = Plant(
       fuel="gas", hhv_eff=0.55, availability=0.91,
       cod_date=date(2030, 1, 1), lifetime=25, net_capacity_mw=700,
       capital_cost={date(2028, 1, 1): 200_000, date(2029, 1, 1): 280_000},
       fixed_opex_kgbp=12_000, variable_opex_gbp_hr=350,
       cost_base_date=date(2029, 1, 1), discount_rate=0.08,
       fuel_carbon_intensity=0.185, carbon_capture_rate=0.0,
   )
   lcoe = plant.calculate_lcoe(0.60, 24.0, 65.0, 10.0).lcoe_gbp_mwh

   # After
   result = calculate_lcoe(
       PlantSpec(
           capacity_mw=700, efficiency=0.55, start_year=2030,
           lifetime_years=25, availability=0.91,
           capital_cost_gbp={2028: 200_000_000, 2029: 280_000_000},
           fixed_opex_gbp=12_000_000, variable_opex_gbp_per_hour=350,
           fuel_carbon_intensity_t_per_mwh=0.185,
       ),
       Scenario(
           load_factor=0.60, fuel_price_gbp_per_mwh=24.0,
           carbon_price_gbp_per_tonne=65.0,
           co2_transport_storage_gbp_per_tonne=10.0,
       ),
       FinancialAssumptions(base_year=2029, discount_rate=0.08),
   )
   lcoe = result.lcoe_gbp_per_mwh

The legacy methods share the scenario calculation, as follows:

=======================  ===================================================
Legacy input or output   Shared calculation behaviour
=======================  ===================================================
Scalar assumptions       Applied to every operating year
Dated NumPy pair         Aligned by year. A dated scalar remains a constant
pandas price Series      Trimmed to operating years, then aligned by year
Capital cost mapping     Sparse spend dates retained, with kGBP input
Cashflow DataFrame       Old column names, dated index, kGBP costs and GWh
LCOE named tuple         Old fields, with GBP/MWh and GBP/kW-year results
=======================  ===================================================

Missing or duplicate operating years raise a validation error. All cashflow
years are discounted, including spend before the discount base year. Custom
hours affect the whole calculation. Annual LCOE is undefined when there is
no generation. These corrections can change legacy results.

Price basis and inflation
-------------------------

With inflation enabled, LCOE is the flat nominal tariff in GBP per net MWh.
Fuel quantities and fuel prices use the HHV basis. Use the financial
settings shown below in a JSON case or pass the same fields to
``FinancialAssumptions``. A real input escalates once from the price base
year irrespective of whether it is a scalar or an annual profile. Declare
already nominal inputs explicitly in mixed cases. The discount base year is
independent of the price base year. Real discount rates are converted to
nominal rates using the same inflation rate. Leave inflation unset to keep
the original calculation.

.. code-block:: json

   {
     "base_year": 2029,
     "discount_rate": 0.08,
     "discount_rate_basis": "nominal",
     "inflation_rate": 0.02,
     "price_base_year": 2029,
     "price_basis": "real",
     "price_basis_overrides": {"fuel_price_gbp_per_mwh": "nominal"}
   }

Whole-life costs
----------------

Supply optional annual schedules in GBP through the plant's
``major_maintenance_gbp``, ``decommissioning_gbp``, and
``residual_value_gbp`` fields in Python and JSON. Enter residual values
as positive amounts. They appear in cashflows as credits. In the CLI
wizard, the corresponding options take year and amount pairs in £m,
such as ``--decommissioning 2056=50 --residual-value 2056=20``.
Streamlit's Whole-life costs editor accepts the same schedules.

All dated events contribute to lifetime LCOE. Annual LCOE is undefined
when generation is zero. The discounted net cost of such years is allocated
to producing years in proportion to their discounted generation.

Focus Studio: editable costs and local drafts
--------------------------------------------

Open the **Try Focus preview** toggle in the Streamlit app. Classic remains the
default and is unchanged. Focus uses one official Streamlit Components v2
widget for its cost readout, comparison and immediate controls. Matrix, Brief
and the annual editing table use native Streamlit controls. The Studio palette
is scoped to the preview. Python validates assumptions, owns revisions and
computes all three measures:

* Whole-life LCOE is discounted lifetime cost divided by discounted net MWh.
* Dispatch SRMC uses modeled fuel, carbon, carbon transport and storage, and
  variable O&M per net MWh in the delivery year. The default covers the first
  six operating years (or fewer for a shorter plant) and weights by discounted
  net generation. A period with no modeled generation has no SRMC readout.
  The estimate holds efficiency constant and excludes start-up and no-load costs.
* Annualised fixed cost divides discounted CAPEX and fixed O&M by discounted
  installed kW-years. This is the engine's fixed-cost metric, not a firm capacity
  charge.

An all-year shift applies a signed percentage to each year of the locked
pricing baseline. Enter 35 for a 35% increase, or -10 for a 10% decrease. This
replaces earlier year-specific changes for that assumption. Use the annual
table to edit or paste several values, or the year range to apply a flat value
or percentage shift. Each Apply is one undoable action. Price edits apply to
eligible fuelled cases in the selected scenario; exact shared prices require
matching input conventions. Load-factor edits affect only the selected
technology/scenario. Undo also works after rebasing or resetting. The comparison
benchmark is independent of the locked pricing baseline.

**What moved?** shows the bridge from that baseline to the working case. Changes
are applied in gas, carbon and load order. Interactions go to the later driver
and displayed contributions reconcile to the displayed change.

**Data & sources → Load DESNZ sample data** opens the bundled 2030 examples
from the 2025 DESNZ assumptions. These are recalculated model inputs across seven technologies,
not copies of official published LCOE results.

Matrix offers a sorted, metric-aware comparison of baseline, working cost and
change, plus the full portfolio grid. Appending separate cases preserves
existing edits and Undo; replacing an edited portfolio requires confirmation.
Brief freezes the rationale, working case, pricing baseline, and comparison
benchmark together. If the active workspace changes, older exports remain
immutable and are explicitly labelled.
Comparisons with incompatible or unconfirmed monetary conventions suppress
numeric deltas. Technologies' costs do not imply equivalent operating roles.

The URL remembers the preview and view. With browser cookies available, a
short-lived, browser-bound in-memory draft can restore committed assumptions,
the pricing baseline, Undo and selection after refresh. Updating the app,
restarting the server, changing browsers or losing the draft can still clear
this recovery. Always use **Save or reopen a working draft** to keep a durable
local JSON copy. The portable file includes inputs, dataset provenance, view
context and theme, but not undo history or frozen Briefs. Keep frozen records via their own download.
Drafts contain assumptions; share them only with people authorised to see them.

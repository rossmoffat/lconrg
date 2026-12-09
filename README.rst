Levelised Cost of eNeRGy Calculator
===================================

.. image:: https://github.com/rossmoffat/lconrg/workflows/Tests/badge.svg
    :target: https://github.com/rossmoffat/lconrg/actions?workflow=Tests
    :alt: Test Status
.. image:: https://codecov.io/gh/rossmoffat/lconrg/branch/master/graph/badge.svg
    :target: https://codecov.io/gh/rossmoffat/lconrg
    :alt: Code Coverage
.. image:: https://img.shields.io/pypi/v/lconrg.svg
    :target: https://pypi.org/project/lconrg/
    :alt: PyPI
.. image:: https://readthedocs.org/projects/lcorng/badge/
    :target: https://lconrg.readthedocs.io/
    :alt: Read the Docs

This is a python package for calculating the levelised cost of energy for a given set of input parameters.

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
The fixed capacity result is annualized in GBP per kW-year.

Existing callers can use Plant.calculate_scenario to reuse their plant inputs.
The original Plant calculation methods retain their existing behavior.

Development
-----------

Install uv, then run these commands from the repository root:

.. code-block:: console

   uv sync --locked
   uv run --locked pytest

Use ``uv run --locked --python 3.10 pytest`` to test the other supported
Python version. Use ``uv run --locked nox --list`` to list the optional
lint, type-check, audit and documentation sessions.

Streamlit app
-------------

Run from the repository root:

.. code-block:: console

   uv run --locked --group app streamlit run streamlit_app.py

Start from the example plant, adjust the base and comparison cases, and review
their LCOE and component costs. Download the annual profile template for
year-by-year inputs, or export either scenario's annual cashflows as CSV.

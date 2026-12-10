Usage
=====

Python API
----------

The scenario API keeps plant specifications, operating assumptions and
discounting separate:

* :class:`~lconrg.PlantSpec` holds the plant's capacity, efficiency,
  lifetime and costs.
* :class:`~lconrg.Scenario` holds operating assumptions such as load factor
  and fuel, carbon and CO₂ storage prices.
* :class:`~lconrg.FinancialAssumptions` holds the discount rate, the
  discount base year and optional inflation settings.

:func:`~lconrg.calculate_lcoe` returns an :class:`~lconrg.LCOEResult` with the
lifetime LCOE, a cost breakdown, the annual cashflow ledger and annual LCOE.

Operating assumptions can be a single value applied to every operating
year, or a mapping (or pandas Series) of year to value. A mapping must cover
each operating year exactly once. Capital and whole-life cost schedules can
be sparse. Years can be integers, :class:`datetime.date` objects or
:class:`numpy.datetime64` values. Costs are in GBP and generation in MWh.

Command line
------------

Installing LCONRG adds an ``lconrg`` command:

.. code-block:: console

   $ lconrg demo                  # compare the example plant at two fuel prices
   $ lconrg wizard                # build a case interactively
   $ lconrg example > base.json   # write an editable JSON case
   $ lconrg run base.json --compare alternative.json --csv cashflows.csv

JSON cases use the same field names and units as the Python API. Fractions
such as load factor and discount rate are written as decimals, and any
constant operating assumption can be replaced by a mapping of year to value.

.. click:: lconrg.cli:main
   :prog: lconrg
   :nested: full

Streamlit app
-------------

From a clone of the repository, run:

.. code-block:: console

   $ uv run --locked --group app streamlit run streamlit_app.py

Start from the example plant, adjust the base and comparison cases, and
review their LCOE and cost components. You can upload year-by-year
operating profiles from a CSV template, and download either case's annual
cashflows.

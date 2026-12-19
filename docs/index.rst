The LCONRG Project
==================

.. toctree::
   :hidden:
   :maxdepth: 2

   usage
   methodology
   ledger-conventions
   architecture/project-case
   architecture/monthly-cash-periods
   architecture/dated-fx
   architecture/currency-curves
   architecture/cash-reconciliation
   architecture/calculation-replay
   international-reference-cases
   reference
   license

LCONRG calculates the levelised cost of energy (LCOE) of a power plant: the
constant price per MWh that recovers the plant's discounted lifetime costs
from its discounted lifetime generation. It works from one annual cashflow
ledger, so the lifetime LCOE, the cost breakdown and the annual cashflows
always agree.

Installation
------------

LCONRG needs Python 3.11, 3.12 or 3.13:

.. code-block:: console

   $ pip install lconrg-uk

The package imports as ``lconrg`` and installs the ``lconrg`` command.
Releases up to 2024.5.26 were published on PyPI as ``lconrg``.

Quick start
-----------

Describe the plant, the operating scenario and the financial assumptions,
then calculate:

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
       plant,
       Scenario(load_factor=0.60, fuel_price_gbp_per_mwh=24),
       FinancialAssumptions(base_year=2029, discount_rate=0.08),
   )
   print(result.lcoe_gbp_per_mwh)
   print(result.cost_breakdown_gbp_per_mwh)
   print(result.annual_cashflows)

See :doc:`usage` for Python and command-line examples,
:doc:`methodology` for how the numbers are calculated, and :doc:`reference`
for the full API.

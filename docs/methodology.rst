Methodology
===========

Annual ledger
-------------

Every calculation builds one annual ledger covering the operating years and
any year with capital or whole-life spending. Each row holds the year's
generation, each cost component and the discount factor. The lifetime LCOE,
the cost breakdown and the annual LCOE are all computed from this ledger.

Generation
----------

Load factor is the share of available hours that the plant runs. The plant
generates at rated net output whenever it runs, so annual generation is::

   capacity (MW) × hours in year × availability × load factor

For example, at 60% load factor and 90% availability the plant generates
for 54% of the year's hours. Fuel use is generation divided by HHV
efficiency. Fuel quantities and fuel prices use the HHV basis.

Emissions are fuel use multiplied by the fuel's carbon intensity. The
captured share incurs the CO₂ transport and storage price, and the
remainder incurs the carbon price. Variable O&M is charged per net MWh
generated, so it is zero in years with no generation.

Discounting
-----------

Costs and generation are discounted to the start of the discount base year
using the year difference from the base year. Years before the base year
are compounded forward. The lifetime LCOE is the sum of discounted costs
divided by the sum of discounted generation.

Inflation and price basis
-------------------------

Inflation is optional. When it is enabled, the LCOE is a flat nominal
tariff in GBP per net MWh:

* Real inputs are escalated from the price base year, which is separate
  from the discount base year. A real input escalates once from the price
  base year, whether it is a single value or an annual profile.
* Inputs that are already nominal can be declared individually through
  ``price_basis_overrides``.
* A real discount rate is converted to a nominal rate using the same
  inflation rate.

Leave inflation unset to keep the original calculation.

Whole-life costs
----------------

Major maintenance, decommissioning and residual value are optional annual
schedules in GBP. Residual values are entered as positive amounts and
appear in the ledger as credits. All dated events contribute to the
lifetime LCOE.

Annual LCOE and cost allocation
-------------------------------

Annual LCOE is undefined in years with no generation. Capital, and the
discounted net cost of years with no generation, are allocated across
producing years in proportion to their discounted generation. As a result,
the generation-weighted average of the annual LCOE equals the lifetime
LCOE.

Annualised capital + fixed O&M
------------------------------

``annualised_fixed_cost_gbp_per_kw_year`` reports the annualised capital +
fixed O&M (£/kW-year): discounted capital and fixed O&M divided by
discounted capacity-years. It covers capital and fixed O&M only. Major
maintenance, decommissioning, residual value, variable O&M, fuel, carbon
and CO₂ transport and storage are not included. The field name is kept for
compatibility.

Negative prices
---------------

Negative fuel, carbon and CO₂ transport and storage prices are accepted
without validation errors, because they occur in some markets. They reduce
the LCOE, which can then be negative. The CLI prints a note and the app
shows an information message when a case uses a negative price in any
year.


Validation and conventions
--------------------------

.. toctree::
   :maxdepth: 1

   ledger-conventions
   architecture/project-case
   architecture/monthly-cash-periods
   architecture/metered-settlement
   architecture/power-contracts
   architecture/generation-schedules
   architecture/concessions
   architecture/commercial-settlement
   architecture/dated-fx
   architecture/currency-curves
   architecture/cash-reconciliation
   architecture/construction
   architecture/debt
   architecture/uk-tax
   architecture/irish-tax
   architecture/cross-border
   architecture/project-waterfall
   architecture/financing-returns
   architecture/debt-sizing
   architecture/debt-workout
   architecture/frozen-financing
   architecture/calculation-replay
   international-reference-cases
   license

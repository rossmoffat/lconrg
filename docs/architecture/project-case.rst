Versioned project files
=======================

:func:`lconrg.load_project` reads a UTF-8 JSON file into an immutable
:class:`lconrg.ProjectCase`. Use :meth:`lconrg.ProjectCase.to_json` to write
the values back as versioned JSON. The writer canonicalises key order and
whitespace. The loader rejects duplicate keys at every depth, missing and
unknown fields in the project metadata, and unsupported schema versions.

Version 1
---------

Version 1 describes a single legal entity. GB and IE identify Great Britain
and the Republic of Ireland as modelling jurisdictions. They do not select
tax or legal treatment. Functional, reporting and financing currencies use
GBP, EUR or USD. Financing currencies are an array of distinct currency
codes and may be empty. Declaring a currency neither converts values nor
creates a financing instrument.

This example records an Irish EUR-functional project with GBP reporting and
USD financing. It can be read and written without running a calculation.

.. code-block:: json

   {
     "schema_version": 1,
     "entity": {
       "id": "ie-power",
       "jurisdiction": "IE",
       "functional_currency": "EUR"
     },
     "reporting_currency": "GBP",
     "financing_currencies": ["USD"],
     "units": {
       "power": "MW_net",
       "generation": "MWh_net",
       "fuel": "MWh_HHV",
       "money": "major_currency_unit",
       "rates": "fraction"
     },
     "dates": {
       "valuation_date": "2030-12-31",
       "first_operating_date": "2032-02-29",
       "reporting_price_date": "2030-12",
       "year_end": "12-31"
     }
   }

The unit declarations are required and use the exact values shown.
A major currency unit means pounds, euros or dollars according to the
relevant currency. Dates are calendar days in YYYY-MM-DD, a reporting
purchasing-power month in YYYY-MM and a recurring fiscal close in MM-DD.
The fiscal close follows the existing annual model's month-end treatment
when its configured day is absent. Valuation and reporting price dates
represent different inputs.

Annual LCOE adapter
-------------------

A GB project with GBP functional and reporting currencies and an empty
financing currency list can include an optional ``annual_lcoe`` object.
It contains inline ``plant``, ``scenario`` and ``financial`` sections that
follow :func:`lconrg.parse_case` input fields. An optional
``financial.dated`` object accepts ``inflation_actuals`` and
``inflation_forecast``. The enclosing project supplies all four date
conventions and derives ``financial.base_year`` from the valuation date.
The project supplies the reporting price year through its reporting month.
``financial.base_year``, ``financial.reporting_price_base_year`` and
``financial.inflation_rate`` are excluded from the annual block.

Call :meth:`lconrg.ProjectCase.to_case` to construct a separate
:class:`lconrg.Case` for :func:`lconrg.calculate_lcoe` or
:func:`lconrg.calculate_annual_cashflows`. The first operating
date must fall in the fiscal period ending in ``plant.start_year``.
Structural validation occurs on load and the existing calculator still
validates the financial and physical inputs. A project without the annual
block round-trips as metadata. This version has no general project ledger,
FX conversion, financing calculation or monthly payments. The adapter
takes inline data only. Resolve market CSVs with the existing legacy loader.

Migration
---------

Keep unchanged files with :func:`lconrg.load_case` or
:func:`lconrg.parse_case`. These APIs keep their existing annual and dated
behaviour. To migrate a compatible dated GBP case, add the entity,
currencies and units to a new version 1 document. Put the three legacy
sections under ``annual_lcoe``. Move the calendar inputs to ``dates``
and retain any CPI actuals and forecast in the annual financial block.
Before removing redundant finance years, verify they match the valuation
year and the reporting price month respectively. Resolve any omitted
calendar inputs against the original case's effective dated conventions.
Compare both calculations before adopting the new file. Undated cases,
cases with unresolved CSV references, and files using legacy annual
inflation can continue to use the legacy loader. Changing to the dated
convention requires a separate, explicit modelling decision.

An unknown version must be migrated before it can load. Future migrations
should declare their source and target versions and preserve the original
input file for replay.

Acceptance reference
--------------------

The GB round-trip fixture uses one full year with a 31 December 2030 fiscal
close and valuation date, real December 2030 costs and no CPI. Independent
arithmetic gives 2 net MW × 100 hours × 0.8 availability × 0.5 load, or 80
net MWh. At 0.5 efficiency, 160 MWh HHV of fuel at £3 per fuel MWh costs
£480. Adding £240 capital and £80 fixed O&M gives £800. The discount factor
is 1 on the valuation date, so the result is £10 per net MWh, of which £6
is fuel.

The March-close fixture keeps the physical and price inputs and moves
valuation to 31 December 2029. The operating fraction is 90/365 and the
discount factor is 1.08 raised to −90/365.25. Capital is unprorated, giving
a present cost of (240 + 560 × 90/365) × 0.9812149735824538, or £370.9799078202.
Dividing by discounted net generation of 80 × 90/365 × 0.9812149735824538
gives £19.1666666667 per net MWh.

The fixture checks the dates and serialised fields exactly and reconciles
generation, discounted cost and tariffs to relative and absolute
tolerances of 1e-12. The Irish fixture verifies leap-day and currency
metadata without making a valuation claim. Tests also exercise unsupported
versions, duplicate keys, invalid units, invalid dates and unsupported
annual inputs. The separate v2026.12.19 regression tests cover the released
legacy calculation and CLI interfaces.

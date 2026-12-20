External generation and storage schedules
=========================================

Use ``settle_generation_schedule`` in Python or ``lconrg settle-schedule
REQUEST.json`` to reconcile external dispatch at one shared AC connection.
The result contains a physical ledger by UTC interval and the existing
metered export ledger. The export ledger accrues revenue by local month
and allocates cash by the supplied payment date.

Request and energy bases
------------------------

Set ``schema_version`` to 1. Supply ``first_day`` and ``end_day`` as ISO
dates, ``calendar`` as GB or IE, ``currency`` as GBP or EUR, and
``interval_minutes`` and ``pricing_resolution_minutes`` as 15, 30 or 60.
The interval duration must divide the pricing duration. Coverage starts at
local midnight on the first day and ends at local midnight on the exclusive
end day, including clock changes. Supply each half-open UTC interval
exactly once in chronological order. Specify ``import_limit_mw`` and
``export_limit_mw`` independently as nonnegative MW.

``intervals`` contains ``start_utc`` and ``end_utc`` as ISO timestamps with
zero UTC offset, signed ``price_per_mwh`` in nominal currency and
``payment_date`` on or after the local accrual date. Supply the applicable
price for each row. Omitted dispatch arrays or assets represent zero flows.

* ``renewables`` uses ``asset``, ``technology`` (wind or solar),
  ``capacity_mw`` at the common AC basis, ``resource_fraction``,
  ``retained_fraction`` and optional ``curtailed_mwh`` (default zero).
  Rated MW times hours times resource fraction gives resource MWh.
  Multiply by retained fraction for available MWh and subtract scheduled
  curtailment for generation. Both fractions lie in [0, 1].
* ``thermal`` uses ``asset``, ``generation_mwh``,
  ``heat_rate_mwh_th_per_mwh`` and ``emissions_tco2e_per_mwh_th``.
  Multiply scheduled AC MWh by heat rate for thermal fuel MWh and multiply
  fuel by the emissions factor. Use the same HHV or LHV convention for the
  heat rate and emissions factor. The caller supplies both factors and the
  emissions scope.
* ``storage`` uses ``asset``, ``charge_mwh`` and ``discharge_mwh``, with
  omitted flows defaulting to zero. The optional top-level ``storage_specs``
  defines each battery with ``asset``, ``capacity_mwh``, ``initial_soc_mwh``,
  ``charge_limit_mw``, ``discharge_limit_mw``, ``charge_efficiency`` and
  ``discharge_efficiency``. Charge and discharge are AC bus quantities.
  Charge times efficiency increases stored energy. Discharge divided by
  efficiency decreases it. Report the differences as conversion losses.
  Efficiencies are in (0, 1]. A battery can charge or discharge once per
  interval and retains its state when idle.

Use a stable identifier per asset. The API rejects repeated identifiers in
a dispatch interval, conflicting generator technologies and flow schedules
for unknown batteries. Energy and loss quantities are nonnegative MWh.
Fuel is MWh thermal and emissions are tonnes CO₂e.

Connection and financial boundary
---------------------------------

The site balance is generation plus battery discharge minus battery charge.
Positive balance is export. Negative balance is import reported as a
positive magnitude. Compare both directions with the respective MW limit
times interval hours. Local generation offsets charging before any grid
import. The API rejects schedules outside physical limits. Comparisons
allow for floating-point roundoff up to four spacings at the relevant
energy scale, capped at 1e-9 MWh. For accumulated battery state the allowance
is 1e-12 times capacity, capped at 1e-9 MWh. The ledger can clip roundoff
overshoots within these allowances.

Only grid export enters the existing meter revenue ledger. Zero-export
intervals remain on the meter grid. Imports, fuel, losses and emissions have
physical quantities and require separate prices to enter cash flows. To
settle PPAs or CfDs, pass ``result.export_observations`` and ``energy_unit="MWh"``
to ``settle_power_contracts`` with the same coverage. Use the contract ledger
cash in place of metered revenue for those sales. Supply contract eligibility
separately where required, including any restrictions on battery discharge.

Scope covers externally scheduled operation. Charging provenance, technology
attribution of shared exports, optimisation, ramping, start-up fuel, standing
battery losses, connection losses, network flows and sub-interval dispatch
are outside the model. Use an input AC basis that already reflects applicable
plant auxiliaries and upstream losses. Heat rate applies to thermal generation
including production used for on-site charging. These interfaces were added
after v2026.12.19 and v2026.12.19.1.

Independent reference
---------------------

The synthetic GB case in ``samples/generation_schedule.py`` covers
31 January 2027 in half-hour intervals. It uses separately specified limits
of 7 MW export and 4 MW import, with exports priced at GBP 50/MWh and paid
on 15 February. Resource fractions, asset assumptions and prices are
synthetic. All intervals after the three below have zero dispatch.

.. code-block:: sh

   uv run --locked python samples/generation_schedule.py > schedule.json
   uv run --locked lconrg settle-schedule schedule.json

.. code-block:: python

   from lconrg import settle_generation_schedule
   from samples.generation_schedule import reference_schedule

   options, intervals, battery = reference_schedule()
   result = settle_generation_schedule(intervals, (battery,), **options)

* A. Wind supplies ``20 × 0.5 × 0.6 × 0.9 − 1.4 = 4`` MWh and solar
  supplies ``10 × 0.5 × 0.4 × 0.95 − 0.4 = 1.5`` MWh. Gas supplies 3 MWh
  using 7.5 MWh thermal and emitting 1.5 tCO₂e. Of 8.5 MWh generated,
  5 MWh charges the battery and 3.5 MWh is exported. The battery stores
  4 MWh, reaches 6 MWh and loses 1 MWh in conversion.
* B. Discharging 2.4 MWh withdraws 3 MWh, yielding 0.6 MWh of conversion
  loss and leaving 3 MWh stored. The full 2.4 MWh is exported.
* C. Gas supplies 1 MWh using 2.5 MWh thermal and emitting 0.5 tCO₂e.
  The battery charges 3 MWh, taking 1 MWh from site generation and 2 MWh
  from the grid. It stores 2.4 MWh, reaches 5.4 MWh and loses 0.6 MWh.
  Grid import reaches exactly ``4 MW × 0.5 h`` and export is zero.

Fuel totals 10 MWh thermal and emissions total 2 tCO₂e. Generation of
9.5 MWh plus 2 MWh of imports equals 5.9 MWh of metered exports plus
3.4 MWh added to storage and 2.2 MWh lost in conversion. The metered
ledger accrues GBP 295 in January and pays GBP 295 in February.
The acceptance checks use 1e-9 absolute and 1e-12 relative tolerances.
The tests also cover allocating these exports to a PPA, negative prices,
clock changes, duplicate dispatch, missing intervals, repeated withdrawals
that reach empty, and connection limits.

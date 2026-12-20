Power contracts and merchant sales
==================================

Use the development wheel for this example. The power contract API and CLI
command were introduced after v2026.12.19 and v2026.12.19.1.

One meter ledger
----------------

:func:`lconrg.settle_power_contracts` uses the same UTC meter validation, local
calendars and energy conversion as :func:`lconrg.settle_metered_intervals`.
Pass one ordered meter stream for whole local days in Great Britain (``GB``) or
the Republic of Ireland (``IE``). The meter and the finest supplied pricing
rule use 15-, 30- or 60-minute grids. Meter resolution must divide pricing
resolution. The versioned difference rules below take hourly inputs. Zero
production is an observation. A missing or duplicated UTC row is an error.
Each timestamp on a repeated local clock hour identifies its own observation.

All rates are nominal in one declared currency (GBP or EUR) per MWh. Meter
energy and the optional ``eligible_energy`` map use the declared input unit
(MWh or kWh). The map, if supplied, has exactly one amount per UTC meter start
and each amount is between zero and measured energy. Commercial examples
otherwise use all measured energy. Quantities in contract terms and results
are always MWh. Stable contract IDs and the required source label identify the
terms. Use a versioned contract or scenario reference for that label.

Each :class:`lconrg.PowerContract` applies from an inclusive UTC start to an
exclusive UTC end. Within the observation run these boundaries must coincide
with the meter grid. Supply exactly one :class:`lconrg.PowerContractInterval`
for each contract and UTC interval in which it applies, including zero-output
rows. Supply the actual or modelled payment date. The rows also carry the
reference price for a CfD or for a PPA with a price-triggered clause. The meter
price is the achieved rate for sales outside a physical PPA, and the meter
payment date is the date for those sales.

Commercial terms
----------------

* A contract requests a fixed quantity per meter interval or a share of the
  original eligible quantity. Fixed delivery is limited to eligible output.
  The difference between the fixed request and delivery is recorded as a
  shortfall. For a fixed physical PPA, an explicit nonnegative shortfall rate
  adds a separate charge on that shortfall. A fixed CfD has no shortfall charge.
* Each contract's deliverable quantity is calculated against the same eligible
  pool. The sum must fit the pool, with a one-floating-point-step tolerance for
  addition (for example 0.1 plus 0.2 versus 0.3 MWh). Merchant residual is
  measured generation less assigned volumes, with residual roundoff clamped to
  preserve the ineligible quantity. A material excess is an error. Supply
  nonoverlapping terms or compatible shares to resolve it. Energy remaining
  outside terms or eligibility is sold at the achieved market rate.
* A physical PPA sale uses the bounded PPA price on allocated MWh. CfD MWh
  retain an actual sale at the meter rate on the meter payment date. The CfD
  adds a signed difference on those MWh at its own payment date, using the
  bounded strike less the CfD reference. For instance, £60 achieved and a £70
  strike against an £80 reference earn £50 per MWh on that tranche. The basis
  difference between the achieved and reference prices remains in the result.
* Optional :class:`lconrg.PowerPriceIndex` terms multiply the base price by the
  supplied level for the local accrual month less the lag in calendar months,
  divided by the base level. The caller supplies a named series, positive
  levels keyed by calendar month start and any publication or forecast
  assumptions. A used month with a missing level is an error. Floors and caps
  apply to the resulting PPA price or CfD strike before the difference is
  calculated. These mechanics implement a full-ratio commercial index.
* The example negative-price rule can suspend when the reference is below zero
  (``negative``) or at or below zero (``nonpositive``). The default (``none``)
  applies no automatic price trigger. The generic terms also accept a supplied
  suspension flag. A suspended PPA releases its MWh to the market and incurs no
  shortfall charge. A suspended CfD keeps its allocation and power sale, with a
  zero difference. These are configurable example terms. Use the signed
  agreement to determine the applicable reference, trigger, release and remedy.

Each interval records one meter value, MWh by allocation and cash by component.
Sum quantities on sale lines to reconcile electricity sold. CfD differences
and shortfall charges carry their calculation quantities for audit and do not
represent additional electricity sold. Accrue each signed amount on the
interval's local date and place it in cash on its supplied payment date. Dates
must be on or after accrual. Monthly totals include zero-activity months through
the last cash date. There is no invoice rounding, FX, annual DCF integration,
netting across projects, or modelled purchase of replacement electricity.

Versioned difference rules
--------------------------

These opt-in rules model the hourly price treatment below. Select them for an
applicable award after confirming the signed terms, timing and project
configuration. Both require a per-hour resolved strike, applicable reference,
settlement date and caller-resolved eligible MWh on the same basis as, and no
greater than, the metered sale quantity. Set ``production_share=1`` on this
resolved quantity. Commercial indexation, floors, caps, suspension flags and
negative-price clauses do not combine with the versioned rules.

``gb-ar6-intermittent-2024-03-13`` (GB, GBP)
   `DESNZ AR6 Standard Terms and Conditions, published 13 March 2024`_, Part 5B,
   applies where the front-end CfD Agreement specifies it. Conditions 16–21
   define applicability, hourly metered quantity, strike adjustments and the
   intermittent reference. The calculation applies the signed strike less
   reference difference on the supplied eligible output and zeros it when that
   reference is strictly negative. Zero reference can earn a difference. The
   caller resolves the contract capacity and loss-adjusted volume, applicable
   agreement, any import deductions, strike adjustments and reference-source
   fallbacks. Baseload, estimated meter data and subsequent billing
   reconciliations require separate treatment.

``ie-ress3-rev1-2023-08`` (IE, EUR)
   `Government of Ireland RESS 3 terms, August 2023 Revision 1`_, section 5.2,
   specify the two-way floating feed-in premium. Section 5.2.4 uses the hourly
   DAM reference for variable projects and the applicable period-average DAM
   reference for non-variable projects. Under section 5.2.6, a positive
   difference is paid only when the hour's DAM price is at least zero and the
   project complied with dispatch instructions. A negative difference remains
   payable regardless of those support tests. Supply the DAM price and the
   boolean dispatch status separately from the reference. Supply the section
   5.2.3 strike and the capacity-capped, loss-adjusted metered quantity already
   resolved. The model applies the hourly energy component. It excludes
   capacity market revenue adjustments, Unrealised Available Energy
   Compensation, PSO forecasting and reconciliation, and the supplier's PPA
   transfer mechanics. Treat this line as the supplier's energy premium, or
   apply it to project receipts only with confirmed equivalent pass-through.

Validate the source data, award-specific terms and recipient cash treatment
before applying either rule beyond the worked scope. Different rounds and
contract variants can have different triggers, index formulas and cash timing.

.. _DESNZ AR6 Standard Terms and Conditions, published 13 March 2024: https://www.gov.uk/government/publications/contracts-for-difference-cfd-allocation-round-6-standard-terms-and-conditions
.. _Government of Ireland RESS 3 terms, August 2023 Revision 1: https://assets.gov.ie/266436/d5d22d6b-133c-40fa-b156-c444a5b7f0ea.pdf

Run the independent control
---------------------------

With the candidate wheel installed, run a copy of
``samples/power_settlement.py`` from outside the checkout. The Python example
constructs the meter and terms directly and calls the public API. The CLI
reads the same inputs and emits the same audit JSON.

.. code-block:: sh

   python power_settlement.py > python-result.json
   python power_settlement.py --request > request.json
   lconrg settle-power request.json > cli-result.json
   cmp python-result.json cli-result.json

The CLI request is a JSON object with ``schema_version: 1``. It contains the
same named options as the Python function, with ``observations``, ``contracts``
and ``contract_intervals`` as arrays of the corresponding input records. Use
ISO 8601 UTC timestamps (``Z`` or ``+00:00``), ``YYYY-MM-DD`` date strings and
string timestamps or dates as keys in the eligibility and index maps. Duplicate
keys, unknown fields, missing required data, and unsupported schema versions
are errors. The output contains the currency, calendar, interval ledger and
monthly rollup. Legacy run and portfolio inputs and outputs use their existing
interfaces.

The synthetic control uses an hourly January/February boundary. The PPA buys
2 MWh per hour where available. The £50 base is indexed with a one-month lag
against level 100. December's 100 gives £50, raised to £52 by the floor.
January's 120 gives £60, lowered to £55 by the cap. The CfD covers half the
eligible output during its term at £70. All omitted hours below have zero
metered generation and no contract. Cash columns show the generator perspective.

.. list-table::
   :header-rows: 1

   * - UTC start
     - Observed / eligible MWh
     - PPA / CfD / merchant MWh
     - PPA sale / penalty (£)
     - CfD sale / difference (£)
     - Merchant sale (£)
     - Net (£)
   * - 31 Jan 22:00
     - 4 / 4
     - 2 / 2 / 0
     - 104 / 0
     - 100 / 60
     - 0
     - 264
   * - 31 Jan 23:00
     - 6 / 5
     - 2 / 2.5 / 1.5
     - 104 / 0
     - 150 / −25
     - 90
     - 319
   * - 1 Feb 00:00
     - 1 / 1
     - 0 / 0.5 / 0.5
     - 0 / 0
     - −10 / 0
     - −10
     - −20
   * - 1 Feb 01:00
     - 1 / 1
     - 1 / 0 / 0
     - 55 / −4
     - 0 / 0
     - 0
     - 51
   * - 1 Feb 02:00
     - 0 / 0
     - 0 / 0 / 0
     - 0 / −8
     - 0 / 0
     - 0
     - −8
   * - 1 Feb 03:00
     - 3 / 2
     - 0 / 0 / 3
     - 0 / 0
     - 0 / 0
     - 75
     - 75

The 15 MWh sold comprise 5 MWh of PPA sales, 5 MWh sold with a CfD and
5 merchant MWh. The two unsuspended shortfall hours total 3 MWh. January
accrual is £583 and February accrual £98. Cash is £395 on 10 February for
achieved market sales, £208 on 15 February for January PPA sales, and £78 on
15 March for February PPA cash (£43) plus CfD differences (£35). Total
accrual and total cash both equal £681. The unpaid balances after January,
February and March are £583, £78 and zero, respectively.

The versioned GB control applies market references of −£1, £0 and £80
against a £70 strike to 4, 5 and 1 eligible MWh. Differences are £0,
£350 and −£10. The Irish control uses a €75 strike. A negative DAM price
blocks a positive difference. A zero DAM price with compliant dispatch
pays ``5 × (€75 − €40) = €175``. A positive difference with noncompliant
dispatch earns zero. A separate case at the €80 reference costs
``1 × (€80 − €75) = €5`` in the same hour with negative DAM and noncompliant
dispatch. These are arithmetic probes using synthetic dates, quantities and
prices. The GB probe uses a date earlier than the publication of AR6 terms.

The automated reference compares dates and interval counts exactly and cash
and energy within ``1e-9`` absolute and ``1e-12`` relative tolerance. The
legacy meter check also reconciles delayed cash and both clock changes in
GB and Ireland independently of the new rate rules.

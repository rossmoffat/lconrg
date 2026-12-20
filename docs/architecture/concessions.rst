Availability and throughput concessions
=======================================

The development Python API and CLI settle one concession from dated, measured
service quantities and supplied commercial terms. The water-service example
uses EUR, cubic metres per day of capacity and cubic metres delivered. The same
interfaces accept other capacity and volume units without conversion. These
interfaces were added after v2026.12.19 and v2026.12.19.1.

Contract and date conventions
-----------------------------

Supply a contract ID, a terms source, the nominal major currency (GBP, EUR or
USD) and one label each for capacity and volume. All capacity quantities and
rates must use the same capacity unit. The same applies to volume. Supply local
calendar dates, without times. Each service period includes its start date and
excludes its end date. Periods form an ordered, contiguous schedule. A stub or
irregular period uses its own supplied rates and quantities.

Report contracted and available capacity for each period on the same
contractual measurement basis. Available capacity is the amount eligible
against the entitlement and must lie between zero and contracted capacity.
Delivered volume is physical delivery over the whole period. These three
quantities are required. Enter zero where a quantity is absent in the contract
or where the measured result is zero. The engine does not infer service or
delivery from a missing observation. Other numeric terms default to zero
except charge caps, which default to no cap. Values must be finite and
nonnegative. The per-period rates are already expressed on the period's basis.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Component
     - Amount from the project perspective
   * - Capacity payment
     - Contracted capacity × period capacity rate
   * - Availability deduction
     - −(contracted capacity − available capacity) × deduction rate,
       limited by the deduction cap
   * - Tariff
     - Delivered volume × tariff rate
   * - Take-or-pay
     - max(effective minimum − delivered volume, 0) × tariff rate
   * - Delivery penalty
     - −max(delivery target − delivered volume, 0) × penalty rate,
       limited by the penalty cap

The effective minimum is contractual minimum volume less explicit minimum
relief, which cannot exceed the minimum. Provide relief already resolved under
the contract for the period. Capacity deductions do not change the minimum.
Take-or-pay adds a billed quantity and does not increase delivered volume or
reduce the target shortfall. A deduction and penalty can both apply in the same
period. Each charge cap is an absolute amount for that charge in the period's
currency. A zero cap waives the charge. Signed net receipts can be negative.

All components accrue on the final included day. Each period has one specified
cash date on or after its accrual date. The audit returns original inputs,
dated period amounts, line quantities with units and signed rates, and signed
amounts before and after caps. Monthly rows book the full delivered quantity
and signed net amount in the accrual month and the net cash in the payment
month. The report includes intervening months through final payment. A period
spanning months accrues entirely in its final month.

This models resolved contract assumptions for a single concession at a time.
Resolve meter interpretation, applicable outage relief, proration, tariff
escalation and any interactions beyond the rules above before supplying inputs.
The model has no tax, FX, invoicing, currency rounding, carry-forward or
make-up rights, reconciliation to actual bank receipts, or project DCF
integration. Numerical operations use floating point.

Worked example
--------------

The repository includes ``samples/concessions/water-service.json``. Run from the
repository root after installing the development candidate, using a strict
schema-version-1 JSON request with ``terms`` and ``periods``:

.. code-block:: console

   lconrg settle-concession samples/concessions/water-service.json

The Python API consumes the same dated inputs through public data classes.
This example reads the same file and parses its local dates:

.. code-block:: python

   import json
   from datetime import date
   from pathlib import Path

   from lconrg import ConcessionPeriod, ConcessionTerms, settle_concession

   request = json.loads(Path("samples/concessions/water-service.json").read_bytes())
   periods = []
   for record in request["periods"]:
       values = dict(record)
       for key in ("start_date", "end_date", "payment_date"):
           values[key] = date.fromisoformat(values[key])
       periods.append(ConcessionPeriod(**values))
   result = settle_concession(ConcessionTerms(**request["terms"]), periods)
   assert [month.cash_amount for month in result.months] == [0, 2500, 0, 3950]

Independent reference
~~~~~~~~~~~~~~~~~~~~~

In June and July 2028, each period entitles the project to EUR 12 per m3/day of contracted capacity
for that period. June has an outage and customer demand below the minimum.
The contract supplies 200 m3 of minimum relief for June. The two charges have
separate caps of EUR 250 and EUR 450. Rates are per period for capacity lines
and per m3 for volume lines.

* June capacity payment is 100 × 12 = EUR 1,200. The outage costs
  (100 − 60) × 9 = EUR 360 before the EUR 250 deduction cap.
* June tariff is 700 × 2.50 = EUR 1,750. The relieved minimum is
  1,000 − 200 = 800 m3. Another 100 m3 is billed at EUR 2.50, adding EUR 250.
  The measured shortfall against the 850 m3 delivery target is 150 m3,
  so the delivery charge is 150 × 4 = EUR 600 before the EUR 450 penalty cap.
  June nets 1,200 − 250 + 1,750 + 250 − 450 = EUR 2,500.
* July has full capacity, no relief and 1,100 m3 delivered against a 1,000 m3
  minimum and 950 m3 delivery target. Net receipts are
  100 × 12 + 1,100 × 2.50 = EUR 3,950. Both charges and the minimum top-up
  are zero.

June accrues on 30 June and pays on 15 July. July accrues on 31 July and pays on
10 September. June through September accrual is EUR 2,500, 3,950, 0 and 0,
respectively. Cash is EUR 0, 2,500, 0 and 3,950. Total accrual and cash are each
EUR 6,450. Delivery totals 1,800 m3. The separate billed top-up is 100 m3.
The example's quantities, dates and amounts reconcile exactly. Fractional
quantity tests use relative tolerance 1e-12 and absolute tolerance 1e-9.

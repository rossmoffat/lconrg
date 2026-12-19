Metered generation and monthly cash
===================================

These examples use a development checkout with the metered settlement Python API.

:func:`lconrg.settle_metered_intervals` accepts ordered
:class:`lconrg.MeteredInterval` records from a metering and pricing source.
Each record supplies the UTC start (inclusive) and end (exclusive),
observed generation, applicable nominal price per MWh, and local payment
date. Declare one energy unit (MWh or kWh) and currency (GBP or EUR) for
the batch. Generation must be nonnegative, including explicit zeros.
Negative prices produce signed outflows. Revenue is MWh multiplied by
price in major currency units. The calculation retains fractional currency
units and performs no invoice rounding.

The caller supplies an inclusive first local date and exclusive last local
date. Local midnight in Europe/London (GB) or Europe/Dublin (Republic of
Ireland) determines each UTC coverage boundary. Every interval must be
present exactly once in chronological order. Use aware UTC timestamps
with zero offset. Repeated local clock times are separate UTC observations.
UTC timestamps also distinguish the accrual day from the day printed in the
timestamp. Accrual uses the local date at interval start. Settlement uses the
actual or modelled payment date supplied for the interval, including dates
outside the observation window. The result returns interval dates and
amounts plus calendar-month totals for generation, accrued revenue and net
cash, including intervening months with zero activity.

Example
-------

This example supplies a half-hour price for each observation on the short
spring day in GB and schedules payment in April.

.. code-block:: python

   from datetime import UTC, date, datetime, timedelta

   from lconrg import MeteredInterval, settle_metered_intervals

   march_31 = date(2024, 3, 31)
   april_1 = date(2024, 4, 1)
   start = datetime(2024, 3, 31, tzinfo=UTC)
   step = timedelta(minutes=30)
   rows = (
       MeteredInterval(start + i * step, start + (i + 1) * step,
                       energy=500, price_per_mwh=40, payment_date=date(2024, 4, 15))
       for i in range(46)
   )
   result = settle_metered_intervals(
       rows, first_day=march_31, end_day=april_1, calendar="GB",
       currency="GBP", energy_unit="kWh", interval_minutes=30,
       pricing_resolution_minutes=30,
   )
   assert result.months[0].accrued_revenue == 920
   assert result.months[1].settled_cash == 920

Independent reconciliation
--------------------------

The following synthetic cases have identical calendar boundaries and counts
for GB and Ireland in 2024. Amounts are GBP in the GB case and EUR in the
Irish case.

* On 31 March, the local clock jumps from 01:00 to 02:00. Midnight at the
  start is 00:00 UTC. The next local midnight is 23:00 UTC on 31 March.
  The 23 elapsed hours contain 46 half-hours. At 500 kWh each there are
  23 MWh and at 40/MWh the March accrual is 920. March cash is zero and the
  15 April receipt is 920.
* On 27 October, the local 01:00 hour repeats. Midnight at the start is
  23:00 UTC on 26 October. The next local midnight is 00:00 UTC on
  28 October. The 25 elapsed hours contain 50 half-hours, totalling
  25 MWh at 0.5 MWh each. With 40/MWh for 48 rows and −20/MWh for the
  two second-occurrence rows (01:00 and 01:30 UTC), October earns
  ``48 × 0.5 × 40 + 2 × 0.5 × (−20) = 940``. October and November cash
  are zero. December receives 940 on 5 December.
* Adding 1 April to the 31 March coverage gives 94 half-hours or 188
  quarter-hours. The UTC boundary between months is 23:00 on 31 March.
  With 0.5 MWh per half-hour or 0.25 MWh per quarter-hour at 40/MWh,
  March earns 920 and April earns 960. With all payments on 15 April,
  April cash is 1,880.

The public API checks in ``tests/test_metered.py`` compare timestamps, dates
and interval counts exactly. Financial and energy comparisons use absolute
tolerance ``1e-9`` and relative tolerance ``1e-12``. The tagged-wheel
baseline and the existing CLI and annual DCF checks run separately.

Supported inputs
----------------

The API covers whole local days in 2000–2099 using the runtime IANA timezone
database. It accepts fixed 15-, 30- or 60-minute metering and price rule
grids aligned to local midnight. The metering duration must divide the rule
duration, so an hourly meter cannot support a half-hour rule. The caller
supplies the applicable per-interval prices and payment dates, including the
price for each occurrence of a repeated local time. The API rejects gaps and
coarser data without estimating intraday generation. Contract price rules,
market-specific settlement numbering, file schemas, invoice rounding and
holiday adjustments are outside this interface.

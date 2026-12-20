From commercial settlement to annual project cash
=================================================

The #159 examples use invented dispatch, terms, rates and payment dates.
They exercise four projects independently. The development wheel is required
for the settlement commands and named capacity quote.

Run the public interfaces
-------------------------

From the repository root, build and install the candidate with Python 3.12
and the locked runtime. Copy the examples outside the checkout to run the
installed Python API and command-line tool on the same data.

.. code-block:: sh

   work=$(mktemp -d)
   uv build --wheel --out-dir "$work"
   uv export --locked --no-dev --no-emit-workspace --format requirements-txt --output-file "$work/runtime.txt"
   uv venv --python 3.12 "$work/venv"
   uv pip sync --python "$work/venv/bin/python" --require-hashes "$work/runtime.txt"
   uv pip install --python "$work/venv/bin/python" --no-deps "$work"/*.whl
   cp -R samples/commercial_settlement samples/concessions "$work"
   cd "$work"
   venv/bin/python commercial_settlement/walkthrough.py out
   venv/bin/lconrg settle-schedule out/gb-schedule-request.json > out/gb-schedule-cli.json
   venv/bin/lconrg settle-power out/gb-request.json > out/gb-cli.json
   venv/bin/lconrg settle-power out/ie-request.json > out/ie-cli.json
   venv/bin/lconrg settle-concession commercial_settlement/availability.json > out/availability-cli.json
   venv/bin/lconrg settle-concession concessions/water-service.json > out/throughput-cli.json
   venv/bin/lconrg portfolio out/gb-project.json --measure project-npv --json > out/gb-npv-cli.json
   venv/bin/lconrg portfolio out/gb-project.json --measure capacity-break-even \
       --target capacity-contract --start-year 2032 --term-years 1 --json > out/gb-quote-cli.json
   venv/bin/lconrg portfolio out/gb-repriced.json --measure project-npv --json > out/gb-repriced-cli.json
   venv/bin/python - <<'PY'
   import json
   from pathlib import Path
   for cli in sorted(Path("out").glob("*-cli.json")):
       python = cli.with_name(cli.name.replace("-cli.json", "-python.json"))
       assert json.loads(cli.read_bytes()) == json.loads(python.read_bytes()), cli
   PY

The Python walkthrough calls ``settle_generation_schedule``,
``settle_power_contracts``, ``settle_concession`` and ``calculate_measure``.
It writes versioned requests, volumes and allocations, an audit of the
modelled invoices and payments, and the annual DCF input. The two power
requests contain all 48 hourly observations, including zero-output hours.
The availability request is checked in beside the walkthrough. The throughput
case reuses the water-service concession from #157.

Read the fixture trace
----------------------

In each ``*-trace.json`` row, join ``physical_id`` to its
``*-physical.json`` record. For GB capacity and ancillary inputs, use
``gb-contract-inputs.json``. A power meter ID includes the UTC interval
start, which also identifies the row in the GB generation schedule. A service
ID uses the concession example and period start. ``stream_id`` identifies the
same commercial component across periods and joins to the GB monthly bridge
and annual receipt audit.

The synthetic invoice ID groups each project's lines by billing source,
accrual date and payment date. Each item has a unique settlement line,
invoice line and scheduled receipt ID. The signed receipt equals the invoice
base plus its adjustment. A nonzero adjustment has its own ID. For
concessions the source record also gives the charge before caps and the
effective quantity for each component. Months with no cash remain explicit
in the settlement reports. The bridge has one row per payment month and
stream appearing in the GB trace and aggregates those rows into annual cash.

Independent arithmetic
----------------------

**GB contracted generator.** Thermal export is 4, 1, 3 and 2 MWh in four
active hours, at 2 MWh thermal fuel per exported MWh and 0.2 tCO2e per MWh
thermal. The 10 MWh uses 20 MWh thermal and emits 4 tCO2e. The physical PPA
ends at midnight on 1 January. The CfD ends an hour later.

.. list-table::
   :header-rows: 1

   * - UTC start
     - Export / PPA / CfD / residual MWh
     - Nominal GBP accrued
   * - 31 December 22:00
     - 4 / 2 / 0 / 2
     - 2 × 50 + 2 × 40 = 180
   * - 31 December 23:00
     - 1 / 1 / 0 / 0
     - 1 × 50 − 1 × 10 = 40
   * - 1 January 00:00
     - 3 / 0 / 1.5 / 1.5
     - 3 × 30 + 1.5 × (60 − 70) = 75
   * - 1 January 01:00
     - 2 / 0 / 0 / 2
     - 2 × 20 = 40

Power accrues £220 in December and £115 in January. Cash posts as £80
on 31 December, £140 on 15 January (PPA £150 less £10), £130 on
1 February (CfD-associated sale £45 and merchant £85), and −£15 on
1 March (CfD difference). Accrual and cash each total £335. The quantities
on the CfD difference and the PPA shortfall do not add to export. Only the
cash from contract settlement enters valuation. The gross export cash
from the schedule calculator serves as a physical audit cross-check.

Three flat capacity settlements bill 800, 600 and 400 kW at £0.10,
£0.20 and £0.25 per billed kW-year, paid each December. Ancillary
receipts of £30 and £25 also pay in December. The monthly cash bridge
gives these annual amounts:

.. list-table::
   :header-rows: 1

   * - Stream ID
     - 2031 GBP
     - 2032 GBP
     - 2033 GBP
   * - ``market-merchant-sale``
     - 80
     - 85
     - 0
   * - ``ppa-ppa-sale``
     - 0
     - 150
     - 0
   * - ``ppa-ppa-shortfall``
     - 0
     - −10
     - 0
   * - ``cfd-cfd-sale``
     - 0
     - 45
     - 0
   * - ``cfd-cfd-difference``
     - 0
     - −15
     - 0
   * - ``capacity-contract``
     - 80
     - 120
     - 100
   * - ``ancillary``
     - 0
     - 30
     - 25
   * - Total receipts
     - 160
     - 405
     - 125

The DCF uses nominal GBP at a 10% nominal hurdle and values 2031 cash at
year zero. Deduct £500 of capex in 2031 and £70 and £10 of stipulated
operating costs in 2032 and 2033. Fuel and emissions in the physical ledger
do not generate extra costs in this control. With discount factors 1, 10/11
and 100/121, cash of −£340, £335 and £115 has NPV £7210/121
(£59.5867768595). Removing the £120 target in 2032 leaves NPV −£5990/121.
Divide the residual cost PV by 600 × 10/11 to obtain a full replacement
rate of £599/6600 per billed kW-year (about £0.0907575757576).

The walkthrough reinserts the returned rate at full precision, which gives
a 2032 replacement payment of £599/11 and keeps £80 and £100 on the
selected stream outside the window, as well as all unrelated receipts.
The repriced 2032 net cash is £2964/11 and the independent discounted sum
is exactly zero.

**Irish merchant.** Three MWh at €40 accrue €120 on 31 December. On
1 January, 2 MWh at −€10 and 1 MWh at €50 accrue €30 net. The December
sale and the €50 January sale pay on 15 January (€170 total).
The −€20 cash posts on 15 February. All 6 MWh sell at the achieved
market rate. December through February cash is €0, €170 and −€20.
2032 receives €150 over those two payment months.

**Availability concession.** In December, 4 contracted lanes at £50 earn
£200. One unavailable lane incurs £80, limited to £60. January earns £200
with all 4 lanes available. Accrual is £140 then £200, paid in January and
February, respectively. The units remain lanes and vehicle passages.

**Throughput concession.** In June the water service accrues €1,200
capacity less €250 capped availability deduction, plus €1,750 tariff on
700 m³, plus €250 for 100 m³ of minimum top-up after relief, less €450
capped delivery penalty. July accrues €1,200 capacity plus €2,750 from
1,100 m³. June through September cash is €0, €2,500, €0 and €3,950.
Measured volume remains 1,800 m³ and capacity remains in m³/day. The
top-up does not create physical delivery. Both concessions use their
contract units and require no power price or electricity quote.

Scope and verification
----------------------

The GB annual manifest carries explicit nominal power and adjustments as
resolved cash of kind ``other`` with their original stream IDs. The
annual schema reserves ``energy`` for one net generation allocation.
Only the separate capacity stream has a replaceable billed quantity.
The public quote rejects a nonlinear capacity price cap field and rejects
a CfD adjustment as a quote target. Carry resolved dated cash into annual
valuation only on a compatible currency and price basis.

These fixtures model scheduled full payments against synthetic invoices.
They exclude invoice tax and rounding, counterparty and bank matching,
part payments, FX, within-year discounting, and legal or lender validation.
Annual DCF is pre-tax and unlevered.

Run ``uv run --locked pytest -q tests/test_commercial_settlement.py``
from the checkout. The checks compare dates, IDs, fixture amounts and
monthly sums exactly, the independently derived annual money and NPV
within £1e-10 absolute, and the rate and discount factors within 1e-12
absolute. Python and CLI JSON are compared as parsed documents.

The prior #232 acceptance covered flat and indexed named replacement,
retained forecast receipts, unrounded repricing and measure-request replay.
The #233 analyst comparison covered base versus full fuel replacement and
base versus shifted capex, annual lines, compatible deltas and offline
replay. The interim #160 analyst checkpoint is recorded on revision
``647b15a842f3d5be12c47373e47c51396c46cae5``. All 14 master CI jobs
passed and the independent cash and tariff round trip reached zero within
£0.00000011. That checkpoint used annual scenario inputs. This walkthrough
adds a dated, metered settlement-to-payment trace and uses the existing flat
quote. The full M2 settlement gate requires separate acceptance.

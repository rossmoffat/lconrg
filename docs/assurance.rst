Assurance and limitations register
==================================

This register covers the public, headless LCONRG Python API and CLI used
for GB and Republic of Ireland infrastructure appraisal, with GBP, EUR and
USD cash and financing in the combinations documented below. The application,
lockfile and inputs are frozen at
`221c86a0 <https://github.com/rossmoffat/lconrg/tree/221c86a0e19befff00eddc5331814720443e4e26>`_,
the master revision after #189. The development wheel reports
``lconrg-uk 2026.12.22.1``. The published wheel of the same version is a
separate comparison. The
`exact master CI <https://github.com/rossmoffat/lconrg/actions/runs/52188747409>`_
passed all 14 jobs. The evidence behind individual claims retains its own
revision, inputs, dates and tolerance.

On 27 December 2026 at 22:53 UK time the owner approved technical validation
for #188 and the forward M8 scope. Qualified assurance for contract and legal
interpretation, production tax use, lender suitability and statutory reporting
requires separate evidence tracked in #308. That work sits outside the M8
gate. Earlier technical decisions retain their original scopes.
`Coordinator decision <https://github.com/rossmoffat/lconrg/issues/136>`_ ·
`M8 gate <https://github.com/rossmoffat/lconrg/issues/191>`_ ·
`Specialist follow-up <https://github.com/rossmoffat/lconrg/issues/308>`_

How to use the register
-----------------------

* **Tested** means the indicated public workflow reconciled on the cited
  fixtures, versions and conventions. Coverage applies at that granularity.
* **Unsupported** means the stated use or input lies outside the documented
  scope. For example, a review without a named capacity quote returns an
  unsupported status for that measure.
* **Experimental** applies to extrapolations awaiting evidence, such as
  real-asset risk calibration or extending the dispatch timing result to
  rolling or materially different solver workloads. Keep these extensions
  experimental until separately validated. The public cases can still use
  explicitly supplied synthetic or analyst assumptions within their documented
  model scope.

Coverage by milestone
---------------------

**M0 · Financial foundations.** Tested annual LCOE with separately dated
cashflows, monthly CPI and explicit exact-date FX for GBP, EUR and USD, and
cash reconciliation by entity, account and currency. The independent worked
cases cover GB wind and Irish infrastructure and keep financing separate
from operating value. Version 1 replay covers saved LCOE cases and portfolios.
Standalone dated ledger and ProjectCase manifests are outside the M0 replay
acceptance.
`Reference inputs and derivations <https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/docs/international-reference-cases.rst>`_ ·
`M0 decision <https://github.com/rossmoffat/lconrg/issues/147#issuecomment-7868438184>`_

**M1 · Appraisal.** Tested annual single-currency, unlevered, pre-tax GBP
and EUR cash, DCF and returns, sensitivity and flat and indexed energy
break-even prices, plus named capacity repricing on billed kW-years.
Reinsert the full returned quote to verify zero NPV on the compatible
hurdle and price basis. The later #272 asset review checks dated nominal and
real NPVs and a flat nominal named replacement quote with delayed service
payments. Its real hurdle reports in December 2026 prices. Its runs value
individual assets. The fixture has no indexed dated replacement result or
portfolio cash.
`M1 decision <https://github.com/rossmoffat/lconrg/issues/154#issuecomment-7873028640>`_ ·
:ref:`analyst-review-preview` · `#272 and dated reference <energy-evidence_>`_

**M2 · Contracts and metering.** Tested eligible and sold volumes, separate
PPA, CfD and merchant amounts, expiry, index lag, invoice adjustments and
delayed cash on supplied terms. The GB wind control uses resolved eligible
MWh and strikes and the negative intermittent reference-price rule of AR6
Standard Terms v6, Part 5B (13 March 2024). It covers zero and negative
reference prices, separate achieved sales and January/February accrual.
Resolve eligibility and contract inputs upstream. The Irish merchant wind
case checks signed prices and payment dates with separate accrual months.
The separate Irish RESS 3 technical control (August 2023 Revision 1,
section 5.2) checks DAM and dispatch-compliance gates on positive differences
and preserves negative differences. It uses caller-resolved terms, excludes
PSO and capacity adjustments, and requires separate evidence for supplier
pass-through. Actual GB billing, Irish imbalance and uplift lie outside these
controls. The external schedule reference checks thermal fuel and emissions,
storage losses, shared connection limits and delayed export cash. Synthetic availability and volume concessions cover caps,
relief, top-ups, separate penalties, leap-day accrual and a later payment
under strict schema v1, with upstream terms supplied. Contract interpretation
and reconciliation to actual receipts require separate evidence.
`M2 decision <https://github.com/rossmoffat/lconrg/issues/160#issuecomment-7889253727>`_ ·
`Energy and contract reference <energy-evidence_>`_ ·
`Versioned power rules <https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/docs/architecture/power-contracts.rst#versioned-difference-rules>`_ ·
`External generation schedules <https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/docs/architecture/generation-schedules.rst#independent-reference>`_ ·
`Concession reference <finance-evidence_>`_

**M3 · Construction, tax, debt and cash.** Tested both construction funding
orders, delays and shortfalls, debt draws, floating fixings, a stub,
capitalised interest, fees and maturity, cash waterfalls in the company's
functional currency, and separately supplied USD debt, hedge and collateral
settlement in EUR. The technical tax evidence uses
``uk-ct-2025-26-v1`` for 12-month periods wholly within 1 April 2025 to
31 March 2027, including the 1 April 2026 main-pool rate change, and
``ie-ct-2025-26-v1`` for full calendar 2025 and/or 2026. Evidence specifies
which allowances, losses, interest boundaries and dated settlements were
exercised and where applicable ancillary VAT and withholding checks live.
It is limited to the stated profiles. Integrated cross-border post-default
reconciliation, broader jurisdiction and date coverage, and comprehensive
filing lie outside this scope.
`M3 decision <https://github.com/rossmoffat/lconrg/issues/167#issuecomment-7961765376>`_ ·
`Component scopes and dated sources <finance-evidence_>`_ · `Construction and debt references <validation-evidence_>`_

**M4 · Finance optimisation.** Tested annual single-facility sizing and
sculpting, service and gearing constraints, dated single-currency covenant,
distribution lock, acceleration and economic recovery, and replay of one
fully drawn senior facility on frozen terms. Dated or multicurrency sizing,
multiple frozen facilities, cross-currency debt or collateral, mixed source
currencies, refinancing, intraperiod rules and reserve feedback in frozen sizing are outside the
applicable acceptance boundaries. The finance reference checks a £110
gearing cap and an exact 42p unpaid claim after recovery in separate cases.
`M4 decision <https://github.com/rossmoffat/lconrg/issues/172#issuecomment-7968311604>`_ ·
`Sizing and workout controls <finance-evidence_>`_

**M5 · Conditional risk.** Tested seeded Monte Carlo and Latin hypercube
draws conditional on supplied joint market paths, including weighted
outcomes and separately labelled unweighted stresses. The recorded scope
covers one financed project and one fully drawn senior facility. Preserve
original versioned inputs, mapping identity, financing, seed and draw
identity for replay. Failure mass contributes to bounds and is reported
separately from economic default. The worked report reconciles 0.90
calculated mass, 0.10 failed mass and unconditional default bounds
[0.10, 0.20]. Same-build replay across workers was checked. Market forecast generation,
grid simulation, trading execution, external-data authentication and
cross-platform bitwise reproducibility are
outside acceptance. Calibration to realised risk and cross-platform replay
remain experimental claims.
`M5 decision <https://github.com/rossmoffat/lconrg/issues/177#issuecomment-7985339413>`_ ·
:doc:`architecture/conditional-risk-report` · `Full-size observations <performance-evidence_>`_

**M6 · Dispatch and storage.** Tested forecast publication timing and
carried state, rolling versus hindsight, thermal commitment, battery losses
and constraints, and one renewable-plus-battery connection with priority
for direct export. The short synthetic cases exercise monthly settlement
and M5 replay. The standalone battery case independently earns £4 cash and
£8 terminal value. Monthly or annual averages can erase hourly contract
gates, spreads and binding constraints. Keep actual degradation, asset
calibration, reserve activation and long-horizon rolling performance
experimental. The full-year benchmark below covers a separate hindsight
battery solve.
`M6 decision <https://github.com/rossmoffat/lconrg/issues/182#issuecomment-7991700134>`_ ·
`Independent storage controls <energy-evidence_>`_ · `Solver and synthetic feasibility controls <validation-evidence_>`_

**M7 · Group and portfolio.** Tested dated economic interest and control,
ring-fenced legal cash, GBP reporting of EUR cash, FX translation and
paired eliminations, and separate joint GB/Irish borrower stress with
supplied USD financing and forwards. In the stress example the common and
independent shock laws give 5th-percentile group DSCR of 0.70x and 0.90x.
Any local default weighs 10% and 19% respectively. Cash consolidation and
financed stress are separate APIs with a handoff through explicit legal
settlement instructions. Joint shocks cannot be inferred from these examples.
Statutory accounts, legal distributions, unsupplied withholding and
real-asset dependence are outside the approved scope.
`M7 decision <https://github.com/rossmoffat/lconrg/issues/186#issuecomment-8125274189>`_ ·
:doc:`architecture/portfolio-stress` · `Cash and noncontrolling interests <finance-evidence_>`_

**M8 · Independent technical evidence.** #187 checks energy, dated
inflation, settlement and analyst repricing. #188 checks concessions, tax,
debt, hedges and consolidation on separate component inputs. #189 checks
performance, replay, installed dependencies and compatibility. The cases
reconcile the exercised interfaces on separate technical fixtures. The #191 acceptance decision
follows the delivery work.
`#187 references <energy-evidence_>`_ · `#188 register <finance-evidence_>`_ ·
`#189 measurements and install matrix <performance-evidence_>`_

Open comparator differences
---------------------------

* **DESNZ 2025.** The published Annex B CCGT arithmetic is reproduced at
  £132.9001931971 per net MWh in real 2024 prices using its labelled
  efficiency and fuel conversion. The onshore wind transcription gives
  £58.227329 against cached £57.97. Removing the final three modelled fixed
  O&M payments to reproduce the workbook's shorter range gives £57.970283.
  The model retains those costs. The detailed evidence documents bases,
  timings and tolerances. `Independent Annex B checks <energy-evidence_>`_
* **Annex A.** Central and high-load reconstructions give £141.203868 and
  £103.028425 versus displayed £147 and £111. The high-load report Table 4
  gives £109 and the £2 workbook-to-report difference remains unresolved.
  The existing Studio analysis reports the low-load check at £401.59 versus
  £424 (−£22.41). That low-load result comes from the existing analysis.
  Exact low-load availability, unrounded net generation and dated spend,
  as well as the department's unrounded fuel and carbon cost paths, are
  unavailable. The #187 environment could not directly access the two XLSX
  files. It used checked-in transcriptions, cached values and the existing
  cell mapping, and read the public report independently. The linked Annex A
  was updated on 18 March 2026. The team kept the original assumptions and
  left the residuals open. `Central and high-load checks <energy-evidence_>`_ ·
  `Existing low-load and Table 4 analysis <https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/apps/studio/docs/studio-desnz-validation.md#annex-a-the-current-2030-sample-and-its-residuals>`_
* **Dated CPI.** The separate external CPI control freezes ONS all-items
  D7BT (2015 = 100) from 16 December 2026. A July-base £1,000 amount
  converts to £1,013.995801 in October and £1,011.196641 in November,
  reflecting the fall in the actual series. The synthetic analyst review
  below uses its own CPI. `Dated CPI and provenance checks <energy-evidence_>`_

Performance and packaging
-------------------------

These reference budgets and measured ranges are from the synthetic workload
runs on 27 December 2026. Each workload was observed in three fresh processes
on Linux x86-64 (Xeon Platinum 8573C, four-CPU quota, 16 GiB), with CPython
3.12.14, NumPy 2.5.5, pandas 3.1.2 and one simulation worker. All 15
observations met their initial target. Measurements are workload-specific.

.. list-table::
   :header-rows: 1

   * - Workload
     - Reference budget
     - Observed median and range
     - Highest peak RSS
   * - Annual DCF, 30 years
     - 100 ms
     - 11.52 ms (8.86–13.52 ms)
     - 131.4 MiB
   * - Monthly finance waterfall, 360 closes
     - 500 ms
     - 4.66 ms (3.42–5.66 ms)
     - 121.5 MiB
   * - Annual risk, 10,000 draws
     - 60 s
     - 14.14 s (12.51–15.28 s)
     - 331.4 MiB
   * - Monthly risk, 10,000 draws
     - 10 min
     - 40.50 s (37.78–41.64 s)
     - 830.9 MiB
   * - Hourly battery dispatch, 8,760 intervals
     - 10 s
     - 4.56 s (4.37–5.16 s)
     - 491.2 MiB

Annual and monthly risk each use 30 annual contractual debt closes per
draw. The monthly risk workload samples 360 monthly observations and then
aggregates cash for annual contractual closes. The separate deterministic
waterfall exercises 360 monthly closes. The full-year dispatch measure is
one perfect-foresight battery MILP on a repeated synthetic price path using
SciPy 1.18.1 / HiGHS 1.12.0 with presolve disabled by the battery
formulation. The reported time covers the timed API call, including solver
lazy import and result allocation. Input setup, replay and JSON writing
are outside the timer. Generalising these budgets to other hardware, rolling
windows, more complex solver searches or monthly contractual debt simulation
requires separate runs. `Workload definitions and commands <performance-evidence_>`_

The built wheel declares Python 3.11–3.13. The six clean installed library
runs passed 1,343 tests each across CPython 3.11.18, 3.12.14 and 3.13.18 with
pandas 3.1.2 and 2.3.3. The headless core provides the CSV and CLI paths.
Parquet uses the optional PyArrow extra and the default dispatch solver
uses the SciPy extra. Isolated core, each extra alone and both extras
passed dependency checks. The audit covers the pinned versions and tested
installs. Studio and other dependency versions are outside that audit.
`Build, dependency and replay evidence <performance-evidence_>`_

Installed-wheel walkthrough
---------------------------

Use Bash, Git, uv and CPython 3.12.14 on Linux. Run from a clone containing
the frozen application revision and the release tag. This extracts immutable
sources and fixtures into a fresh directory and runs the installed Python and
entry point outside both checkouts. The review fixture consists of the
versioned request and its referenced sibling input trees.

.. code-block:: bash

   set -euo pipefail
   repo=$PWD
   work=$(mktemp -d)
   mkdir "$work/frozen" "$work/run" "$work/inputs"
   git archive 221c86a0e19befff00eddc5331814720443e4e26 | tar -x -C "$work/frozen"
   frozen="$work/frozen"
   cp -R "$frozen/samples/review" "$frozen/samples/split-case" "$work/inputs/"
   uv build --directory "$frozen" --wheel --no-sources --out-dir "$work/wheels"
   uv export --directory "$frozen" --locked --no-default-groups --no-emit-workspace \
       --extra dispatch --extra parquet --format requirements-txt \
       --output-file "$work/runtime.txt" --quiet
   uv venv --python 3.12.14 "$work/venv"
   python="$work/venv/bin/python"
   cli="$work/venv/bin/lconrg"
   uv pip sync --python "$python" --require-hashes "$work/runtime.txt"
   uv pip install --python "$python" --no-deps "$work"/wheels/*.whl
   uv pip check --python "$python"
   cd "$work/run"
   request="$work/inputs/review/plants.review.json"
   "$cli" review "$request" > preview.json
   "$cli" review "$request" --execute --snapshot snapshot.json > execution.json
   "$python" -I - "$request" <<'PY'
   import json
   import sys
   from importlib.metadata import version
   from pathlib import Path

   import lconrg
   from lconrg import capture_review, execute_review, preview_review

   assert Path(lconrg.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
   assert version("lconrg-uk") == "2026.12.22.1"
   request = Path(sys.argv[1])
   captured = capture_review(request, execute=True)
   assert captured == json.loads(Path("snapshot.json").read_bytes())
   assert preview_review(request) == captured["plan"] == json.loads(
       Path("preview.json").read_bytes()
   )
   assert execute_review(request) == captured["execution"] == json.loads(
       Path("execution.json").read_bytes()
   )
   PY

   "$python" -I "$frozen/docs/examples/validation/review_reference.py" execution.json
   mv "$work/inputs" "$work/moved-inputs"
   "$cli" review snapshot.json --replay > replay.json
   cmp execution.json replay.json
   "$python" -I - <<'PY'
   import json
   from pathlib import Path

   from lconrg import replay_review

   assert replay_review("snapshot.json") == json.loads(Path("execution.json").read_bytes())
   PY

   "$python" -I "$frozen/docs/examples/validation/energy_reference.py" "$frozen"
   "$python" -I "$frozen/docs/examples/validation/finance_coverage.py"
   env -u PYTHONPATH "$python" -s "$frozen/docs/examples/risk/conditional_risk_report.py"

The independently derived dated report reference checks 36 unique requests,
30 calculated rows and six skips. For the central base CCGT at the 10%
nominal plant hurdle, 100 MW × 4,000 h × 25% gives 100,000 net MWh.
£8m of power sales less £6.1m operating costs gives £1.9m on 31 December
2028. The £6m and £4m capex outlays fall on 31 December 2026 and 2027. The capacity
stream supplies £500,000 on 31 January 2029 and £525,000 on 31 January 2030.
Discount each payment from 31 December 2026 using signed ACT/365.25.
This gives −£7,265,480.46 NPV. For the quote, remove the £500,000 receipt
and divide the £7,675,320.920649 retained PV shortfall by the discounted
25,000 billed kW-years (100 MW × 1,000 × 0.5 × 0.5). This gives
£374.551641953369 per billed kW-year. Reinsert the full quote and check zero
NPV. The reference checks 1,220 values with absolute tolerances of £0.005
for cash/PV, 1e-10 for rates, 1e-7 for quantities and 1e-12 for factors.
The complete Python and CLI reports compare as parsed JSON, and CLI replay
compares byte for byte. See the separate energy and finance references for
their units, tolerances and additional controls. `Reference arithmetic and
scope <energy-evidence_>`_ · `Finance fixture controls <finance-evidence_>`_

Independent walkthrough review
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A fresh GPT-6.3 Astra high technical review used a separately built wheel from
the frozen source. It derived the dated central and high-gas CCGT controls
from the raw files, reconciled the retained 2029 service receipt with its
2030 payment, and reproduced the Python/CLI report and offline replay.
The central reference gives −£7,265,480.457495590 NPV and a
£374.551641953369 quote. The high-gas reference gives −£10,355,457.439382987
and £525.340900686566. The largest of these NPV differences was below £1e-8
and the largest quote difference below £6e-13 per billed kW-year.
The reviewer also reproduced the frozen report reference's 1,220 comparisons.
Maximum absolute differences were £2.579e-8 for cash/PV, 9.917e-13 for rates,
3.151e-11 for quantities and 2e-15 for factors.

Independent checks reconciled the synthetic concession cash at €2,500 in
July and €3,950 in September, the weighted February power observations
at £32.50 and £19.25 per MWh with the unweighted stress excluded, and the
USD hedged liability settling at 12,680 EUR cents and leaving 3,820 EUR
cents. Those examples matched exactly. The risk report also reproduced
1/10 failed mass, 1/10 measured default mass and 380/9 pence conditional
expected shortfall. Review corrected the documented invocation for the
risk example so that the frozen script can import its adjacent fixture.
These are separate technical controls on supplied inputs.

Release compatibility
---------------------

The hash-checked published v2026.12.19 wheel reproduces the six pinned
captures covering all 30 recorded DESNZ scenarios, the ten-member portfolio,
CLI comparison JSON, dated tariffs, CPI audit and undated-audit rejection.
From the repository root, run the
`pinned baseline recipe <https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/docs/baseline-2026.12.19.md#reproduce>`_.
The current baseline tests check values to 1e-12 relative and absolute
tolerance after projecting away the additive ``market_price_bases`` JSON
field or CSV column in three captures.

Under identical locked dependencies and with the same tagged fixtures,
#189 compared the six newer captures and standalone central GB CCGT
CLI JSON byte for byte among the accepted M7 development wheel
(``d78368422a0b38dde5ec7f778d1182d7e1277189``), the published
v2026.12.22.1 wheel and the M8 development wheel. It also compared the
three M7 group examples with the candidate. For the direct comparison to
v2026.12.19, three captures were identical and the remaining three differed
only by the additive provenance above. The baseline claim is confined to
those six released surfaces. For later functionality use the installed
replay, group and component checks from the relevant revision.
`Exact package and capture evidence <performance-evidence_>`_

Reproduce the newer comparisons
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Continue in the walkthrough shell. The helper reuses the existing baseline fixture collectors
under all three installed versions, with the tag supplying identical inputs
and the frozen checkout supplying one collector implementation.

.. code-block:: bash

   mkdir "$work/tag-inputs" "$work/m7" "$work/published"
   git -C "$repo" archive v2026.12.19 | tar -x -C "$work/tag-inputs"
   git -C "$repo" archive d78368422a0b38dde5ec7f778d1182d7e1277189 | tar -x -C "$work/m7"
   uv build --directory "$work/m7" --wheel --no-sources --out-dir "$work/m7-wheel"

   wheel=lconrg_uk-2026.12.22.1-py3-none-any.whl
   url=https://files.pythonhosted.org/packages/d2/69/3bae3b3e3caf22fcb8d3ef38af1676e44c8d4cf628b712d07560cf00b0e0
   curl -fsSL "$url/$wheel" -o "$work/published/$wheel"
   (
       cd "$work/published"
       printf '%s  %s\n' 979653c38f4bb023216dc5b9114a994078ec41c00aee02ba54e37a1f00e9de9f "$wheel" |
           sha256sum --check
   )

   for build in m7-wheel published; do
       env="$work/$build-env"
       uv venv --python 3.12.14 "$env"
       uv pip sync --python "$env/bin/python" --require-hashes "$work/runtime.txt"
       uv pip install --python "$env/bin/python" --no-deps "$work/$build/$wheel"
       uv pip check --python "$env/bin/python"
   done

   for build in venv m7-wheel-env published-env; do
       env="$work/$build"
       output="$work/$build-captures"
       mkdir "$output"
       "$env/bin/python" -I - "$frozen" "$work/tag-inputs" "$output" <<'PY'
   import json
   import runpy
   import sys
   from pathlib import Path
   from tempfile import TemporaryDirectory

   import lconrg

   assert Path(lconrg.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
   frozen, inputs, output = map(Path, sys.argv[1:])
   helpers = runpy.run_path(str(frozen / "tests/baseline_2026_12_19.py"))
   with TemporaryDirectory(dir=output.parent) as scratch:
       for name, capture in helpers["CAPTURES"].items():
           result = capture(inputs, Path(scratch))
           (output / f"{name}.json").write_text(
               json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
               encoding="utf-8",
           )
       (output / "audit.csv").write_text(
           helpers["audit_csv"](inputs, Path(scratch)), encoding="utf-8", newline="\n"
       )
   PY
       gas=samples/desnz/2025/2030-portfolio/gas-ccgt__2030-central.json
       "$env/bin/lconrg" run "$work/tag-inputs/$gas" --json > "$output/central-cli.json"
   done
   diff -ru "$work/m7-wheel-env-captures" "$work/venv-captures"
   diff -ru "$work/published-env-captures" "$work/venv-captures"

   for example in group_funding consolidate_portfolio stress_financed_portfolio; do
       script="$frozen/docs/examples/group/$example.py"
       "$python" -I "$script" > "$work/candidate-$example.txt"
       "$work/m7-wheel-env/bin/python" -I "$script" > "$work/m7-$example.txt"
       cmp "$work/candidate-$example.txt" "$work/m7-$example.txt"
   done

M9 readiness assessment
-----------------------

The documented APIs, frozen inputs and ledger/audit fields are suitable
inputs for an M9 readiness review. The central walkthrough provides a
repeatable comparison for candidate displays. Keep unsupported or
experimental results labelled, preserve units, currency, price month and
settlement or accrual date, and reconcile each displayed result to its
public API on the same inputs. Preserve headless operation and distinguish
asset-level appraisal from group funding and conditional risk. M9 still
requires its own API-to-display checks. Starting M9 depends on the separate
M8 gate decision, and Studio work remains deferred until then. Gate
acceptance and any release or deployment are separate owner decisions.
`M8 acceptance tracker <https://github.com/rossmoffat/lconrg/issues/191>`_ ·
`M9 tracker <https://github.com/rossmoffat/lconrg/issues/195>`_

.. _energy-evidence: https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/docs/energy-validation.md
.. _finance-evidence: https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/docs/finance-coverage-validation.md
.. _performance-evidence: https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/docs/performance-validation.md
.. _validation-evidence: https://github.com/rossmoffat/lconrg/blob/221c86a0e19befff00eddc5331814720443e4e26/docs/validation.md

# LCONRG Studio: implementation plan

## Decision

Build **Focus** first: keep one technology/scenario and a named baseline in view
while testing assumptions and comparing LCOE. Add **Matrix** as a portfolio review
mode and **Brief** as a frozen decision output. Three surfaces, one workspace, one
calculation engine. Keep Classic as the default while Focus is opt-in. The first
cut is not a new valuation methodology, a dispatch optimiser, an account
system, or a replacement for the CLI.

## Delivery map

Tracking issue: [#67](https://github.com/rossmoffat/lconrg/issues/67).

| Stage | Issue | Depends on |
| --- | --- | --- |
| 01 · Foundation | [#69](https://github.com/rossmoffat/lconrg/issues/69) Define the portfolio model and lock engine parity | None |
| 02 · Preview | [#70](https://github.com/rossmoffat/lconrg/issues/70) Build the opt-in Focus workspace and comparison | [#69](https://github.com/rossmoffat/lconrg/issues/69) |
| 02 · Preview | [#71](https://github.com/rossmoffat/lconrg/issues/71) Stage JSON cases and explicit market CSV attachments | [#69](https://github.com/rossmoffat/lconrg/issues/69) |
| 02 · Preview | [#72](https://github.com/rossmoffat/lconrg/issues/72) Make scoped edits and recomputation atomic | [#69](https://github.com/rossmoffat/lconrg/issues/69) |
| 03 · Integrate | [#74](https://github.com/rossmoffat/lconrg/issues/74) Wire live gas and load edits into Focus | [#70](https://github.com/rossmoffat/lconrg/issues/70), [#71](https://github.com/rossmoffat/lconrg/issues/71), [#72](https://github.com/rossmoffat/lconrg/issues/72) |
| 03 · Integrate | [#77](https://github.com/rossmoffat/lconrg/issues/77) Show the effective assumptions and reconciled ledger | [#70](https://github.com/rossmoffat/lconrg/issues/70), [#72](https://github.com/rossmoffat/lconrg/issues/72) |
| 04 · Verify | [#76](https://github.com/rossmoffat/lconrg/issues/76) Verify Focus in browsers and measure live-edit latency | [#74](https://github.com/rossmoffat/lconrg/issues/74), [#77](https://github.com/rossmoffat/lconrg/issues/77) |
| 05 · Default decision | [#79](https://github.com/rossmoffat/lconrg/issues/79) Decide when Focus can replace Classic as the default | [#76](https://github.com/rossmoffat/lconrg/issues/76) |
| Follow-on · Matrix | [#75](https://github.com/rossmoffat/lconrg/issues/75) Add Matrix review to the shared workspace | [#70](https://github.com/rossmoffat/lconrg/issues/70), [#72](https://github.com/rossmoffat/lconrg/issues/72) |
| Follow-on · Brief | [#73](https://github.com/rossmoffat/lconrg/issues/73) Freeze and replay a portable decision revision | [#72](https://github.com/rossmoffat/lconrg/issues/72), [#71](https://github.com/rossmoffat/lconrg/issues/71) |
| Follow-on · Brief | [#78](https://github.com/rossmoffat/lconrg/issues/78) Render a print-ready decision Brief | [#73](https://github.com/rossmoffat/lconrg/issues/73), [#77](https://github.com/rossmoffat/lconrg/issues/77) |
| Optional · Validation | [#68](https://github.com/rossmoffat/lconrg/issues/68) Reconcile the DESNZ CCGT benchmark independently | None |

## How to work

Follow [the repository PR workflow](implementation-plan.md): one small branch
and PR per issue, from current `master` after its dependencies merge. Give
parallel work different file or module ownership until their integration PR.
Each PR should report user impact, tests and deferrals. Keep unmerged dependent
work out of the release path. This planning branch contains no implementation and
is not a long-lived feature integration branch. Default changes, dependency
floors and package publication need separate maintainer decisions.

Suggested parallel work after the portfolio contract: Classic-preserving Focus
shell, import intake, and revision logic. Integrate only once their contracts
pass. Use synthetic, public fixtures. No internal assets, customer data, or work
assumptions are needed.

## Technical design

- **Headless adapter.** App-only modules (proposed `lconrg_app/`) own stable
  technology/scenario/pair IDs, explicit pair mappings, resolved effective
  inputs, source/basis metadata, and valid/missing/invalid states. Resolve to
  existing `Case` and `calculate_lcoe`. Keep CLI and Python API contracts; leave
  numeric rules inside the current engine.
- **Intake.** Stage JSON/CSV uploads and explicitly bind each referenced CSV
  to uploaded bytes. Keep current local path semantics for the CLI but never
  use paths supplied by web uploads for server reads. Check size/count/year
  bounds and duplicate keys/IDs/years, annual coverage and price basis. Users
  can explicitly commit only valid rows without losing the rejected diagnostics.
- **State.** Keep a working revision, one selected pair and one immutable named
  comparator. Distinguish baseline, technology inputs, shared scenario inputs
  and precise pair overrides. Fingerprint canonical effective values plus engine
  version, not mutable source objects. Isolate uploaded data per browser session.
  One commit publishes one valid revision to the headline, comparisons, evidence
  and downloads. Invalid drafts leave a clearly labelled last-good revision;
  undo restores the original inputs, not an approximation from displayed values.
- **Rendering.** Start with native Streamlit at the declared 1.50 floor.
  Keep live widgets and dependent visible outputs inside a single
  [fragment](https://docs.streamlit.io/1.50.0/develop/api-reference/execution-flow/st.fragment)
  or full rerun; do not rely on externally mounted widgets updating. Compare
  after slider release or Enter, not each drag pixel. Defer bespoke components
  until tests show a gap. Keep the pinned pair stable when ranks move.
- **Comparison.** Show £/MWh, signed delta, output and financial basis.
  Block numeric deltas where unlike units or incompatible conventions lack a
  valid normalisation. Different discount rates are assumptions to disclose,
  not automatically incompatible conventions. Label excluded, missing and
  invalid cases; never turn them into zeros. Do not equate LCOE ranking with
  capacity value, risk-adjusted investment merit, or dispatch substitutability.
- **Evidence and exports.** Use one result per revision for printed numbers,
  annual ledger CSV and labelled assumptions (including effective versus loaded
  gas curve). Keep construction/closure years and signed credits; zero-output
  annual LCOE is undefined. Freeze canonical, versioned inputs/results with hash
  and timestamp; portable export and replay come before printable Brief.
  Unknown schema or version mismatch must never look like exact replay.

## Design contract

Focus is the default *Studio* surface, not initially the default app. Use the
chalk/pine palette, tabular numerals, restrained accents, and clear names for
technology, scenario and comparator. The order is selection, result, edits,
comparison, evidence. On a phone the same information flows in one column.
Matrix uses a full grid when appropriate and a single-scenario ranking on small
screens; provide an explicit accessible selected-pair control. Brief is
paper-like, uses a short decision summary and clearly identifies its frozen
revision. Support keyboard, visible focus, text alternatives and
[reflow](https://www.w3.org/WAI/WCAG22/Understanding/reflow.html); do not use
colour or hover as the only cue.

## Worked acceptance case (synthetic)

| Action | Active CCGT, nominal £/MWh | Check |
| --- | ---: | --- |
| Load Reference, pin the loaded CCGT | 86.79 | Pin stays linked to the loaded revision |
| Increase the shared Reference gas curve 25% | 98.53 | Only fuelled Reference cases move |
| Lower selected CCGT load factor from 60% to 48% | 102.90 | Only the selected pair moves; delta +£16.11/MWh |
| Undo both edits | 86.79 | Exact input and ledger values restored |

Working CCGT PV costs decline from £3.10bn to £2.94bn after both edits, but
PV generation declines further, from 35.74 to 28.59 TWh. Check all identities
using unrounded engine outputs. This fixture is separate from the existing
£83.46/MWh Classic regression and £94.37 comparison. If Brief is built, freeze
the edited case before undo and verify replay is untouched after reverting.

## Release gates

1. Keep the existing engine goldens and AppTest suite unchanged. Add headless
   resolver/invalidation and replay tests. Use the repo CI (Python 3.11–3.13);
   baseline command: `uv run --locked --group app pytest`. Launch using
   `uv run --locked --group app streamlit run streamlit_app.py`.
2. Test real browser import and recovery, keyboard and accessibility, and
   no page-wide horizontal scroll at 320 CSS px. Verify Safari/iPhone and
   assistive technology before switching defaults. Check the 1.50 dependency
   floor, not only the current lock.
3. On a documented warmed 10×8 synthetic workspace record p50/p95 after at
   least 50 committed edits; separate case/local and shared edits, active result
   and ranking, and report cold import separately. Targets (not measured here):
   visible acknowledgement ≤100 ms; active result p95 ≤250 ms. Choose
   optimisations based on traces and prove affected-result correctness.
4. Retain the Classic workflow and fallback through preview. Audit current
   slider/exact edit, annual profile/forecast and basis conflicts, capital timing,
   lifecycle costs, second-case comparison, negative prices, and annual exports.
   Mark any parity gap openly. Document rerun/rollback; release Classic→Focus
   default only with maintainer approval. Matrix, Brief, and optional external
   reconciliation are not blockers. Do not tag or publish PyPI for this plan.

No code or measurement results are claimed by this planning document.

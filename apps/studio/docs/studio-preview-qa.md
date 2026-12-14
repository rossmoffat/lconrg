# Studio preview assurance and rollback

Studio is opt-in. Start the normal Streamlit entry point and turn on **Try
Focus preview**. Switch it off to return to Classic; a new session starts
in Classic. For a deployment rollback, redeploy the previous approved git
ref. It does not require republishing the Python library or changing the
calculation engine. Studio state is session-local; export a Brief/snapshot
before leaving a session if you need a reproducible copy.

## Browser smoke

The browser QA scripts are separate from pytest. Run these commands from
`apps/studio` using the member's `browser` group:

```sh
uv run --locked --package lconrg-studio --group browser python -m playwright install chromium
uv run --locked --package lconrg-studio python -m streamlit run streamlit_app.py \
  --server.headless=true --server.address=127.0.0.1 --server.port=8502 \
  --server.fileWatcherType=none --browser.gatherUsageStats=false
```

In another shell, also from `apps/studio`:

```sh
uv run --locked --package lconrg-studio --group browser python -m qa.studio_browser smoke
```

The runner uses the production entry point, exercises the keyboard and live
revision, reconciles a downloaded ledger, opens the Matrix on a narrow screen,
renders a downloaded Brief, and uploads a deliberately broken file alongside a
good file. No work data are used. If a run fails, see
`studio-qa-artifacts/*-failure.png` and the smoke run's `smoke-trace.zip`. View a trace with
`python -m playwright show-trace <file>` in the Playwright environment.
If using a sanctioned compatible Chromium binary already installed, pass
`--executable /absolute/path/to/chromium`. For WebKit install the official
Playwright WebKit browser, then pass `--browser webkit`; that is not an iPhone
Safari pass. The Studio browser workflow runs Chromium with both the locked
Streamlit release and the 1.51.0 floor, plus an advisory WebKit job.
To reproduce the floor locally, add `--with 'streamlit==1.51.0'` to the
Streamlit server command. The locked Chromium job also uses the browser's
actual 400% tab zoom at 1280px and checks a 320px CSS viewport and that a
focused input remains on screen. To repeat, run the normal entry point above
and then:

```sh
uv run --locked --package lconrg-studio --group browser \
  python -m qa.studio_zoom
```

This test uses the full bundled headless Chromium browser with a temporary
profile and zoom-only extension. It does not change a user's browser
settings. A narrow viewport in the regular smoke test is a separate check.

## Warm 10×8 performance

See the [latest warmed and novel input profile](studio-performance-profile-2026-12-14.md) for the revised measurement method and results.

Start the test-only wrapper, which stages the 80 synthetic pairs as two valid
40-file batches before calling the normal entry point. It does not ship in
the app or change upload limits:

```sh
uv run --locked --package lconrg-studio python -m streamlit run qa/studio_benchmark_app.py \
  --server.headless=true --server.address=127.0.0.1 --server.port=8502 \
  --server.fileWatcherType=none --browser.gatherUsageStats=false
uv run --locked --package lconrg-studio --group browser \
  python -m qa.studio_browser benchmark --edits 50
```

Run the commands in separate shells. Use comparable runner hardware and browser
versions, and note server location and concurrent load. The benchmark measures
50 warmed Enter commits per scope after three warm-up edits; case-only and
shared-scenario samples are separate. Each scope alternates two already-warmed
values; this is a repeat-edit test with possible cache hits, not a test of
the first calculation for novel inputs. The timer starts at the real keydown and
uses browser animation frames after a visible busy status or new revision for
acknowledgment, and after a new headline and coherent revision for completion.
The selected comparison row must match the working quote, and the evidence
panel must carry the same revision number. Store future raw runs as CI artifacts rather than adding them to the library documentation.
Raw results, p50/p95,
browser build, CPU count and median local HTTP health-probe RTT are saved in
`studio-qa-artifacts/benchmark.json`. The health probe is not the WebSocket
round-trip latency. Cold JSON staging/commit and cold navigation to rendered
preview are reported separately; the staging metric excludes network file
upload and browser binding work. The performance workload uses signed
all-year edits committed with Enter; the per-year editor is exercised in
browser smoke, not in the timed sample.

Targets, not guarantees: p95 visible acknowledgment ≤100 ms and active
headline ≤250 ms on the documented runner. If no earlier busy state painted,
the report calls the first visible committed revision the acknowledgment and
labels it `revision_visible`. Timing on shared CI is diagnostic. Do not change
the default because the harness ran or because an empty result omitted a
measurement; check the values and compare to a stable runner.

## Components v2 measurement, 13 December 2026

The [raw 100-edit run](studio-benchmark-2026-12-13.json) used Chromium
151.0.7922.34, Streamlit 1.68.0, Playwright 1.62.0 and Python 3.12 on a
managed Linux runner (AMD EPYC 9V74, 9 logical CPUs exposed). The local
browser and server shared the runner, with concurrent unrelated work;
these are diagnostic timings, not a controlled performance comparison
or a hosted-service guarantee. Loopback HTTP health probe median: 44.00 ms.
Each scope warmed three times and then alternated two known values 50 times.

| Scope | Samples | Visible acknowledgment p50 / p95 | Active result p50 / p95 |
| --- | ---: | ---: | ---: |
| One case: load factor | 50 | 6.50 / 14.20 ms | 489.60 / 614.00 ms |
| One scenario: shared gas | 50 | 7.05 / 13.80 ms | 510.65 / 662.70 ms |

All samples painted the new **Updating…** indicator before the result.
The cold synthetic staged import took 561.39 ms server-side; navigation
until the seeded marker and first headline took 3,179.26 ms in the browser.
The visible-acknowledgment target passed. The 250 ms active-result target
did **not** pass in either scope. Keep Focus opt-in. For the next measurement,
separate the Python computation time from transport, rerender and paint on an
otherwise idle runner before choosing where to optimise. No claim is made
about a first-time edit through the browser, a real iPhone, or a remote session.

A separate process-level check timed only Python's `Workspace.apply` on the
same fixture (50 edits per scope after warm-up, no browser or evidence render).
With repeat values, p95 was 0.25 ms case-only and 1.18 ms shared. With 50
distinct values, p95 was 8.86 ms case-only and 71.56 ms shared. This does not
identify the precise browser bottleneck, but it makes the Streamlit rerun and
render path a better first place to investigate than rewriting the calculator.

The browser smoke test also asserts a persistent polite announcement after
a successful edit and verifies access to the annual-values table. This
checks the DOM contract, not what an actual screen reader says.

## Earlier local observation (before the visible indicator)

One 100-edit diagnostic run completed on Chromium 138.0.7204.0, Streamlit
1.68.0 and Linux (9 logical CPUs). The loopback HTTP health probe took a
median 43.90 ms; browser, server and instrumentation shared the runner.

| Scope | Samples | Acknowledgment p50 / p95 | Active result p50 / p95 |
| --- | ---: | ---: | ---: |
| One case: load factor | 50 | 296.20 / 354.20 ms | 296.20 / 354.20 ms |
| One scenario: shared gas | 50 | 299.55 / 382.60 ms | 299.55 / 382.60 ms |

The first acknowledgment was the committed revision every time; no earlier
busy paint was detected. All samples checked the active metric, selected
comparison row and evidence revision. The cold staged import took 529.95 ms
server-side, and browser navigation to the seeded marker took 2,860.29 ms.
Neither target was met in this observation. Check first-time inputs and rerun
on a controlled runner before a default switch or a latency claim.

## Classic parity and rollout decision

Rechecked on master `195bea4` ([#100](https://github.com/rossmoffat/lconrg/pull/100)).
This compares analyst workflows, not just the shared calculator: being able
to import a value is not the same as being able to change it in the app.

| Workflow | Classic | Focus preview | Rollout implication |
| --- | --- | --- | --- |
| Exact edits and sliders | Paired exact fields and sliders for operating inputs | Exact signed shifts for all years or a selected year range, plus an annual grid for eligible gas, carbon and load edits; no general slider replacement | Have analysts accept the different workflow or provide a replacement before changing the default. |
| Annual profiles and forecasts | Upload annual-profile CSVs directly; optional market forecast | Load annual inputs in case JSON and explicitly bind a market CSV when referenced; in-app gas, carbon and load edits do not cover general annual profiles such as availability or efficiency | **Blocker:** keep Classic for direct annual-profile uploads and unsupported profiles unless there is an approved equivalent. |
| Plant, finance and capital timing | Change plant and finance assumptions; build or edit annual capital spend in-app | Inspect loaded inputs and cost timing; amend the case JSON and re-import to change them | **Blocker:** no in-app equivalent for building a case or retiming capital spend. |
| Maintenance, decommissioning and residual value | Add, edit and remove dated lifecycle schedules in-app; enter residual value as a positive credit | Imported lifecycle schedules flow through the same calculator and ledger, but there is no in-app lifecycle editor | **Blocker:** no in-app equivalent for adjusting dated costs or residual value. |
| Compare separate cases | Edit a second case independently in the same calculator; reuse or upload a separate forecast | Load or append separate case files, compare in the same workspace and pin a peer; gas can intentionally update an eligible scenario group, while load changes only one case | Covers comparing loaded alternatives, not creating or changing every input on a second case inline. |
| Signed values | Signed fuel and carbon prices; help explains negative fuel input | Signed gas/carbon annual values for eligible fuelled cases; bounded load factor; residual credits show as signed costs in the ledger | Keep signed input and denominator validation covered; a negative all-year shift is not the same as a negative price. |
| Ledger and handoff | Annual cashflow CSV | Revision-specific ledger CSV; printable Brief and portable replay with the frozen case and basis identified | Both offer a ledger; freeze a Brief for review and save a portable working draft if further edits are needed. |

### Go/no-go

**Keep Classic as the default.** Keep Focus opt-in with the existing launcher and
the supported single Components v2 widget. A cutover would require:

1. An analyst walkthrough of the missing material workflows above, then
   implementation of equivalents or explicit maintainer approval of named
   deferrals and their Classic fallback.
2. The 10×8 performance evidence in [#76](https://github.com/rossmoffat/lconrg/issues/76).
   The [latest 10×8 recheck](studio-latency-recheck.md) improved warmed-edit
   timings but still missed the active-result target. Passing the automated
   functional checks is not evidence that latency meets the target.
3. Manual assistive-technology and real-device checks below, with results
   recorded, plus a successful automated rollback check.
4. Explicit maintainer sign-off on the default switch in
   [#79](https://github.com/rossmoffat/lconrg/issues/79).
   Keep the switch separate from any version bump, tag or PyPI publication.

### Fallback and evidence checklist

- **Fallback:** save a working draft first if you need to continue editing, or
  freeze and save a Brief for the decision record. Turn off **Try Focus preview**
  to return to Classic; changing modes does not transfer assumptions between
  the two calculators. A fresh link without Studio parameters opens Classic.
  For a deployment rollback, redeploy the last approved git ref.
- **Automated:** `qa.studio_polish` checks the real launcher initially shows
  Classic, opts into Focus, returns via the toggle, clears the Studio URL
  parameters, and restores the Classic **£83.46/MWh** fixture after reload.
  [#100's passing browser checks](https://github.com/rossmoffat/lconrg/pull/100/checks)
  cover Chromium on locked and floor Streamlit, WebKit, narrow reflow and a
  separate real 400% Chromium zoom run. The engine and Classic AppTests cover
  the legacy calculation independently.
- **Manual, pending:** use a real screen reader and keyboard to traverse the
  toggle, case selectors, assumption edit modes, table and download controls.
  Confirm one useful edit announcement and that keyboard focus stays visible.
  DOM status, contrast and keyboard checks do not substitute for this.
- **Manual, pending:** on an actual iPhone in Safari, check portrait reflow,
  signed entry, file chooser and download of the CSV ledger and Brief. Also
  inspect A4 pagination of a Brief with long tables. Desktop WebKit and
  headless PDF generation are not sign-off for these checks.

Record the date, tested revision, device/browser and assistive-technology
versions, exact flow and any blocking issue when doing the manual checks.

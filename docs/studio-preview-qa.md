# Studio preview assurance and rollback

Studio is opt-in. Start the normal Streamlit entry point and turn on **Try
Focus preview**. Switch it off to return to Classic; a new session starts
in Classic. For a deployment rollback, redeploy the previous approved git
ref. It does not require republishing the Python library or changing the
calculation engine. Studio state is session-local; export a Brief/snapshot
before leaving a session if you need a reproducible copy.

## Browser smoke

The QA scripts are separate from pytest and do not change the shipped
dependency groups. Run at the repository root:

```sh
uv run --locked --group app --with 'playwright==1.62.0' python -m playwright install chromium
uv run --locked --group app python -m streamlit run streamlit_app.py \
  --server.headless=true --server.address=127.0.0.1 --server.port=8502 \
  --server.fileWatcherType=none --browser.gatherUsageStats=false
```

In another shell:

```sh
uv run --locked --group app --with 'playwright==1.62.0' python -m qa.studio_browser smoke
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
Streamlit release and the 1.51.0 floor, plus a separately reported WebKit job.
To reproduce the floor locally, add `--with 'streamlit==1.51.0'` to the
Streamlit server command. The locked Chromium job also uses the browser's
actual 400% tab zoom at 1280px and checks a 320px CSS viewport and that a
focused input remains on screen. To repeat, run the normal entry point above
and then:

```sh
uv run --locked --group app --with 'playwright==1.62.0' \
  python -m qa.studio_zoom
```

This test uses the full bundled headless Chromium browser with a temporary
profile and zoom-only extension. It does not change a user's browser
settings. A narrow viewport in the regular smoke test is a separate check.

## Warm 10×8 performance

Start the test-only wrapper, which stages the 80 synthetic pairs as two valid
40-file batches before calling the normal entry point. It does not ship in
the app or change upload limits:

```sh
uv run --locked --group app python -m streamlit run qa/studio_benchmark_app.py \
  --server.headless=true --server.address=127.0.0.1 --server.port=8502 \
  --server.fileWatcherType=none --browser.gatherUsageStats=false
uv run --locked --group app --with 'playwright==1.62.0' \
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
panel must carry the same revision number. Raw results, p50/p95,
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

A feature can be available through a case file without being editable in the
Studio interface. Keep those distinctions visible when considering rollout.

| Workflow | Classic | Focus preview | Rollout implication |
| --- | --- | --- | --- |
| Exact edits and sliders | Paired sliders and exact fields | Signed all-year and exact-year edits for gas, carbon and load; no general slider replacement | Assess the workflow change with analysts before replacing Classic. |
| Annual inputs and forecasts | Direct annual-profile CSVs and optional market forecast | Annual inputs in a case JSON; explicitly bind a market CSV at import | Keep Classic for direct annual-profile uploads unless there is an agreed replacement. |
| Plant, finance and capital timing | Edit plant/finance assumptions and annual capital spend in-app | Loaded inputs are inspectable; change these inputs in the case file and re-import | Material gap for building a scenario from scratch in the browser. |
| Maintenance, decommissioning and residual value | Add, edit or remove a dated lifecycle schedule in-app | Supported by the engine and imported case, but no in-app lifecycle schedule editor | Material gap for adjusting lifecycle spend in the browser. |
| Compare and export | A separately editable second case; annual cashflow CSV | Portfolio comparison, locked pricing baseline and independent pinned peer; revision-specific cashflows and frozen Brief | Both workflows exist, but Studio does not reproduce the inline second-case form. |
| Signed prices | Exact signed price inputs | Signed exact-year gas/carbon prices are supported for eligible fuelled cases; load remains bounded | Retain signed price and edit-scope regression coverage. |

**Decision: leave Classic as the default.** The unresolved browser-editing
gaps, failed active-result timing gate, and pending manual accessibility and
device checks mean this is not a cutover recommendation. Record any explicitly
approved deferrals and get maintainer sign-off before changing the default.
The fallback remains the same launch command and opt-in toggle. No PyPI
release, tag, or version bump is part of this review.

## Before enabling Studio by default

- Test 320, 390, 768 and 1440 CSS-px viewports with no page-wide horizontal
  scrolling. The full Matrix may have its own contained scrolling. Confirm
  the separate 400% Chromium tab-zoom check. A resized viewport alone
  is not a zoom test.
- Use a screen reader and keyboard to traverse the preview toggle, case
  selectors, both assumption edit modes, the table alternative and download
  controls. Confirm one useful edit announcement; check that the focused
  control stays visible and that the chart legend and values are readable
  without colour. Automated DOM checks are not screen-reader/contrast sign-off.
- Run a real iPhone Safari check including portrait reflow, keyboard and signed input,
  file chooser, downloadable ledger, and Brief; test print pagination on A4,
  especially for longer tables. A successful headless PDF generation is not a
  visual print sign-off.
- Confirm Classic by default, an easy rollback and unchanged API/CLI and legacy
  £83.46/MWh behaviour. Review browser traces, benchmark evidence and any open
  QA issues before considering a default switch or making performance claims.

# Studio latency profile, 14 December 2026

Measured on application commit `cc8863c` (the #101 merge), running the real
Streamlit app through the QA fixture. Environment: Chromium 138.0.7204.0,
Playwright 1.62.0, Streamlit 1.68.0 and Python 3.12 on managed Linux
(AMD EPYC 9V74; 9 logical CPUs visible). The browser and server ran on the
same machine via loopback. These are diagnostic results, not a release gate
on a controlled runner or a claim about performance in deployment.

## 80-case result

Ten technologies × eight scenarios, eight fuelled technologies. Each run
uses a fresh browser session, with assumptions and evidence open. Each
edit scope does three unmeasured warm-ups. The warmed run alternates two
primed values. The novel run then measures 50 distinct values in each
scope, all distinct from its warm-up values. Scopes run in sequence.
The working revision, selected comparison and evidence must agree at every
measurement. All 200 measured edits showed the busy indicator first.

All numbers are milliseconds; columns show **p50 / p95**.

| Inputs | Scope | Visible acknowledgment | Committed headline | Workspace.apply | Outside Workspace.apply |
| --- | --- | ---: | ---: | ---: | ---: |
| Warmed | Load, one case | 5.65 / 14.60 | 252.75 / 376.80 | 0.35 / 0.55 | 252.29 / 376.38 |
| Warmed | Gas, one scenario | 5.80 / 17.50 | 265.20 / 341.10 | 1.56 / 2.31 | 263.74 / 339.44 |
| Novel | Load, one case | 7.40 / 13.90 | 319.05 / 402.50 | 11.84 / 14.29 | 306.28 / 390.07 |
| Novel | Gas, one scenario | 6.40 / 14.30 | 421.60 / 536.70 | 78.56 / 104.59 | 343.94 / 446.81 |

| Run | Cold staged import, server ms | Cold navigation to fixture and headline, browser ms | Median local HTTP health probe, ms |
| --- | ---: | ---: | ---: |
| Warmed | 603.14 | 3203.52 | 43.80 |
| Novel | 862.29 | 2832.20 | 44.20 |

The staged import excludes device file selection and network upload. The
health probe is not the round-trip time of the Streamlit edit WebSocket.

## What the split means

The browser clock starts on the actual Enter key event. The headline and
target working revision must be present and the headline stable across two
animation frames. This survives Streamlit replacing the component's shadow
host. The QA wrapper measures the unmodified `Workspace.apply` call around
validation, calculation/cache and atomic commit. The last column is the
per-edit browser duration less that call. It combines submit/transport,
other server work (including chart/evidence preparation), client render and
frame delay. It is not a direct measurement of any one of those stages.
The runtime marker and timing probe are QA-only.

The result must be judged against **100 ms p95 for acknowledgment** and
**250 ms p95 for the committed headline**. Focus remains opt-in. The
remainder suggests measuring the render/transport path next, rather than
changing the calculator. Compare evidence collapsed versus open, then
separate callback, evidence serialization, WebSocket and client rendering
with traces on a controlled runner and a representative network. Do not
treat these measurements as a before/after improvement: the detector was
made remount-safe and the runner was not held idle.

## Repeat and release checks

Use the existing [benchmark launch instructions](studio-preview-qa.md) and
the same port and Playwright/Streamlit versions. Pass
`--input-pattern warmed --out <warmed-results>` and
`--input-pattern novel --out <novel-results>` as separate browser runs.
Each JSON records per-edit input, both timing scopes, revision, quote and
summary percentiles.

Actual iPhone Safari and a real screen reader remain unverified. Keep #76
open for those checks and the performance target; #79 separately governs
any default switch.

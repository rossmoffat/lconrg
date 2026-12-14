# Studio Focus latency and accessibility recheck (#76)

## What already shipped

The Focus assurance work in #93 is on `master`: the browser smoke, a
repeatable 10×8 latency harness, and the [previous QA evidence](studio-preview-qa.md).
The #100 audit extended the browser tests to validate the actual Streamlit
entry point across 320, 390, 651, 700, 768 and 1440 CSS-pixel viewports, plus
actual Chromium 400% browser zoom. The PR passed Chromium against both the
locked Streamlit version and its supported 1.51.0 floor, and passed WebKit.
The smoke checks keyboard navigation, a live status announcement in the DOM,
upload recovery, annual-data and cash-flow alternatives, and the ledger ratio.
Desktop WebKit and the DOM status check do **not** replace manual iPhone Safari
and screen-reader verification.

## Latest baseline

The baseline was the clean #100 merge commit
[`195bea4`](https://github.com/rossmoffat/lconrg/commit/195bea441551488364ef1618718d6081529622ac),
tested on 13 December 2026. Runner: managed Linux x86_64, AMD EPYC 9V74,
9 logical CPUs visible; Chromium 138.0.7204.0, Playwright 1.62.0, Streamlit
1.68.0 and Python 3.12.16. The browser and server shared the runner via
loopback. The median HTTP health probe was 45.40 ms (not a WebSocket RTT).
The staging time was 511.26 ms; cold navigation to the first visible quote
took 2,795.70 ms. Staging excludes browser upload and binding.

| Scope | Measured edits | Visible acknowledgment p50 / p95 | Revised headline p50 / p95 |
| --- | ---: | ---: | ---: |
| Load factor, one case | 50 | 3.30 / 15.60 ms | 393.10 / 570.40 ms |
| Gas price, one scenario | 50 | 5.95 / 13.70 ms | 406.70 / 617.20 ms |

After three warm-ups per scope, the harness alternated two existing values.
All 100 measured edits painted the busy status first and then showed a
different headline; the active comparison row matched the headline and the
evidence caption matched the working revision on every edit. This describes
a warmed repeated-input workflow, not first-time values or a hosted server.

Both acknowledgment p95 measurements met the 100 ms goal. Both active-result
p95 measurements missed the 250 ms goal. A single diagnostic run on a managed
runner is not a stable release gate, and does not guarantee other users'
timings. Reproduce with the [existing harness and command
sequence](studio-preview-qa.md#warm-108-performance), retaining the output
JSON and keeping hardware, browser, fixture and concurrent load comparable.

## Single-pass component callback trial

The existing Components v2 trigger now applies a validated widget action in
its supported callback, before Streamlit reads the current state to paint
the page. This removes the extra explicit rerun for the tested edits without
changing the calculator or making Focus the default. A separate smoke run
passed against the candidate with the same browser and locked Streamlit.

| Scope | Baseline headline p50 / p95 | Callback headline p50 / p95 | p95 change |
| --- | ---: | ---: | ---: |
| Load factor, one case | 393.10 / 570.40 ms | 271.55 / 475.10 ms | −95.30 ms (17% lower) |
| Gas price, one scenario | 406.70 / 617.20 ms | 256.15 / 412.20 ms | −205.00 ms (33% lower) |

The candidate measured 50 edits per scope using the same fixture, browser and
procedure. The visible acknowledgment p50 / p95 was 5.10 / 15.20 ms case-only
and 5.90 / 15.20 ms shared. The candidate health probe median was 44.80 ms.
Cold staged import was 724.88 ms; cold navigation reached the first visible
quote after 3,510.53 ms. These separate, sequential runs on the managed runner
were not controlled for other load. The warmer edits were faster in this
trial, but this does not establish a sustained improvement or a cold import
regression. Both result p95 measurements were still above 250 ms.

## Remaining release checks

- Repeat on a controlled runner, including new input values and representative
  network delay, before making a performance claim.
- Verify keyboard order/focus, one useful edit announcement, annual data and
  downloads with a real screen reader; an accessibility-tree assertion is not
  equivalent to an audible result.
- Exercise actual iPhone Safari in portrait with the on-screen keyboard,
  signed and exact-year entry, device file chooser, ledger download and Brief.
- Keep Focus opt-in until the outstanding checks and the separate Classic
  parity decision (#79) have been reviewed.

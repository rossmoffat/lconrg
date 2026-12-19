# Studio benchmark phase timings

The QA fixture seeds 10 technologies across 8 scenarios, including 8 fuelled technologies. Each browser run opens assumptions and evidence, then measures the load factor edit for a single case and the gas price edit for a shared scenario. Each scope discards three warm-up revisions. The warmed run repeats primed values. The novel run uses 50 distinct values per scope. Every measured edit checks that the headline, selected comparison and evidence belong to the committed revision.

## Measurement boundaries

- **Visible acknowledgment** starts at the Enter key event and ends on the first browser frame showing the busy state. If the busy state clears between frames, the result records the committed revision as the acknowledgment fallback.
- **Committed headline** ends on the second consecutive animation frame with the changed, idle headline and target revision visible. **Browser render to paint** measures the interval between those two frames. This gives the updated DOM a paint opportunity and measures frame confirmation.
- **Server callback** measures the Focus action callback in Python and includes **Workspace.apply**, which measures calculation, cache lookup and atomic commit. Both durations are associated with the committed revision.
- **Server rerun to Focus** measures script entry to the Focus mount call, at which point the component payload has been built. **Full server rerun** measures script entry through the original entry point’s stop boundary. Work after Focus handoff can overlap browser work.
- **Transport residual** is committed-headline duration minus callback, server rerun to Focus and browser render to paint. It combines transport, scheduling, server work after handoff and browser work before the first qualifying frame. **Outside Workspace.apply** retains the old complement. The calculations combine elapsed durations, with each clock used only to time events on its own side. The separate HTTP health probe measures loopback HTTP round-trip time.

## Candidate measurements

These runs used the 2026.12.18 working tree based on d8dcec1 after replacing
unnecessary full-portfolio copies for widget revision checks. The server used
Python 3.12.14, Streamlit 1.68.0, pandas 3.1.2 and NumPy 2.5.5. The shared
Linux runner had a two-CPU quota and an 8 GiB memory limit. System Chromium
156.0.8078.79 connected over loopback. The test suites finished before the
measured run. Earlier concurrent runs are excluded because CPU load differed.
Each table reports p50 / p95 / maximum in milliseconds for 50 edits per scope.

### Warmed inputs

Median HTTP round trip was 44 ms.
Staging the cold import took 720.591 ms on the server.
Navigation to the cold fixture marker took 4305.95 ms in the browser.

| Phase | Case load factor | Shared gas price |
| --- | ---: | ---: |
| Visible acknowledgement | 3.85 / 12.20 / 15.30 | 4.25 / 11.80 / 14.50 |
| Active metric | 199.35 / 356.80 / 373.90 | 200.35 / 309.20 / 443.00 |
| Workspace.apply | 0.45 / 1.10 / 3.00 | 2.41 / 4.51 / 7.16 |
| Callback including apply | 21.73 / 33.69 / 38.62 | 22.93 / 37.40 / 67.62 |
| Rerun to Focus | 85.40 / 125.06 / 276.05 | 108.25 / 136.04 / 298.77 |
| Full rerun | 153.39 / 289.14 / 338.41 | 184.72 / 242.02 / 469.98 |
| Browser frame confirmation | 16.10 / 45.70 / 86.10 | 13.10 / 34.80 / 104.90 |
| Transport and scheduling residual | 66.38 / 206.48 / 248.91 | 52.20 / 115.80 / 214.86 |

### Novel inputs

Median HTTP round trip was 48.8 ms.
Staging the cold import took 914.944 ms on the server.
Navigation to the cold fixture marker took 4483.74 ms in the browser.

| Phase | Case load factor | Shared gas price |
| --- | ---: | ---: |
| Visible acknowledgement | 3.75 / 6.10 / 15.90 | 4.20 / 15.30 / 38.10 |
| Active metric | 224.55 / 448.60 / 544.50 | 294.95 / 373.10 / 528.60 |
| Workspace.apply | 19.25 / 31.98 / 61.07 | 106.03 / 130.54 / 151.00 |
| Callback including apply | 46.26 / 70.59 / 90.14 | 128.40 / 151.84 / 169.19 |
| Rerun to Focus | 81.61 / 135.04 / 170.53 | 86.81 / 110.86 / 112.84 |
| Full rerun | 151.11 / 266.65 / 302.19 | 153.28 / 199.67 / 280.51 |
| Browser frame confirmation | 16.35 / 37.00 / 43.30 | 14.10 / 38.60 / 57.90 |
| Transport and scheduling residual | 67.05 / 322.73 / 401.74 | 52.23 / 141.32 / 318.51 |

All 200 measured edits passed the revision and displayed-value checks.
Visible acknowledgement met the 100 ms p95 target in the warmed run.
The active metric exceeded 250 ms p95 in both warmed scopes. Keep Focus
opt-in. The next profiling pass should separate rerun work before component
mount from browser scheduling and delivery. The residual combines multiple
activities, so it cannot identify network delay on its own. These results
do not establish a speedup over the historical runner.

## Reproduce

From the repository root, start the QA server in a dedicated process.

```sh
PYTHONPATH="$PWD/apps/studio" LCONRG_QA_ENTRY_POINT="$PWD/streamlit_app.py" \
  .venv/bin/streamlit run apps/studio/qa/studio_benchmark_app.py \
  --server.headless true --browser.gatherUsageStats false --server.fileWatcherType none \
  --server.address 127.0.0.1 --server.port 8513
```

Run each input pattern in a fresh browser session.

```sh
for pattern in warmed novel; do
  PYTHONPATH="$PWD/apps/studio" uv run --locked --package lconrg-studio --group browser python -m qa.studio_browser \
    benchmark --base-url http://127.0.0.1:8513 --executable /usr/bin/chromium \
    --input-pattern "$pattern" --edits 50 --out "/tmp/lconrg-bench-8513-$pattern"
done
```

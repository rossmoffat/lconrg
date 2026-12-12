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
good file. No work data are used. If a browser fails, see
`studio-qa-artifacts/*-failure.png` and `*-trace.zip`. View a trace with
`python -m playwright show-trace <file>` in the Playwright environment.
If using a sanctioned compatible Chromium binary already installed, pass
`--executable /absolute/path/to/chromium`. For WebKit install the official
Playwright WebKit browser, then pass `--browser webkit`; that is not an iPhone
Safari pass. The Studio browser workflow runs Chromium with both the locked
Streamlit release and the 1.50.0 floor, plus a separately reported WebKit job.
To reproduce the floor locally, add `--with 'streamlit==1.50.0'` to the
Streamlit server command.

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
shared-scenario samples are separate. The timer starts at the real keydown and
uses browser animation frames after a visible busy status or new revision for
acknowledgment, and after a new headline and coherent revision for completion.
The evidence panel must carry the same revision number. Raw results, p50/p95,
browser build, CPU count and median local HTTP health-probe RTT are saved in
`studio-qa-artifacts/benchmark.json`. The health probe is not the WebSocket
round-trip latency. Cold JSON staging/commit and cold navigation to rendered
preview are reported separately; the staging metric excludes network file
upload and browser binding work. The performance workload uses exact-entry
commits; exercise a physical slider drag separately.

Targets, not guarantees: p95 visible acknowledgment ≤100 ms and active
headline ≤250 ms on the documented runner. If no earlier busy state painted,
the report calls the first visible committed revision the acknowledgment and
labels it `revision_visible`. Timing on shared CI is diagnostic. Do not change
the default because the harness ran or because an empty result omitted a
measurement; check the values and compare to a stable runner.

## Before enabling Studio by default

- Test 320, 390, 768 and 1440 CSS-px viewports with no page-wide horizontal
  scrolling. The full Matrix may have its own contained scrolling. Run real
  desktop 400% browser zoom separately; a resized viewport isn't that test.
- Use a screen reader and keyboard to traverse the preview toggle, case
  selectors, each exact input and slider, table alternative, and download
  controls. Confirm one useful edit announcement; check that the focused
  control stays visible and that the chart legend and values are readable
  without colour. Automated DOM checks are not screen-reader/contrast sign-off.
- Run a real iPhone Safari check including portrait reflow, keyboard/slider,
  file chooser, downloadable ledger, and Brief; test print pagination on A4,
  especially for longer tables. A successful headless PDF generation is not a
  visual print sign-off.
- Confirm Classic by default, an easy rollback and unchanged API/CLI and legacy
  £83.46/MWh behaviour. Review browser traces, benchmark evidence and any open
  QA issues before considering a default switch or making performance claims.

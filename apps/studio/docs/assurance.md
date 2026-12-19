# Studio browser assurance

The `Studio browser smoke` workflow runs the real Streamlit entry point in isolated lanes. Chromium with the lockfile-resolved Streamlit version and Chromium with the supported floor, Streamlit 1.51.0, are mandatory. WebKit uses the locked dependencies and is advisory. Each lane uploads its smoke report and trace/screenshots on failure; the locked Chromium lane also checks browser tab zoom at 400%.

The browser group pins Playwright to 1.62.0. Install browser system dependencies and the selected browser separately from running the smoke scripts, so an installation failure is distinguishable from an application failure. The scripts cover the interactive Focus and Matrix journeys, narrow viewports, saved revisions and sparse matrix selection, including both scenario/technology selection orders and the high gas case at 103.03.

This automation is functional and visual evidence, not a complete accessibility audit. Keyboard and touch behavior, visible focus and target sizing receive spot checks; screen-reader announcements, semantic quality across assistive technologies, and human judgment of contrast and content remain manual review items.

For a stability run, manually dispatch **Studio browser smoke** with
`repeat_chromium` enabled. Each mandatory lane runs ten consecutive smoke and
polish journeys, with a separate artifact directory for each pass. An assertion
failure stops that lane and retains its trace. The normal check runs once.
On Ubuntu 24.04 the installation step uses the runner's signed Ubuntu archive
configuration and excludes third-party package sources for that step.

For local testing a compatible installed Chromium can be supplied via
`--executable /usr/bin/chromium`. Record that browser version separately from
the Playwright distribution. Streamlit 1.51 uses a BaseWeb portal and current
Streamlit exposes an input with a linked listbox. The test checks the selected
value with the appropriate API and waits for the new scenario's Gas CCGT row
before changing the technology.

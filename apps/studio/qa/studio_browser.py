"""Run opt-in browser smoke or warmed latency checks against Streamlit."""

# ruff: noqa: S101 -- this file is a standalone test runner.

import argparse
import csv
import io
import json
import os
import platform
import re
import statistics
import sys
from contextlib import suppress
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Any

from playwright.sync_api import Browser, Error, Locator, Page, expect, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from qa.studio_data import json_upload, sample_upload

METRIC = ".studio-quote-number"
REVISION = re.compile(r"^Working revision R?(\d+)(?:$| ·)")
WIDTHS = (320, 390, 651, 700, 768, 1440)
SHIFT_LABEL = "All-year shift (%)"

# Start at Enter in the browser; exclude Python polling time.
TIMING = """
({fieldLabel, targetRevision, metricSelector}) => {
  window.__studioQA?.stop?.();
  let observing = true;
  function stop() {
      observing = false;
      document.removeEventListener("keydown", capture, true);
  }
  function capture(event) {
      const field = event.composedPath().find(node =>
          node instanceof HTMLInputElement &&
          node.getAttribute("aria-label") === fieldLabel);
      if (!field || event.key !== "Enter") return;
      document.removeEventListener("keydown", capture, true);
      const started = performance.now();
      let surface = field.getRootNode();
      const initialMetric = surface.querySelector(metricSelector)?.textContent.trim();
      const revisionLabel = new RegExp(
          `^Working revision R?0*${targetRevision}(?:$| ·)`);
      let ack = null, candidate = null, readyAt = null;
      function frame() {
          if (!observing) return;
          const elapsed = performance.now() - started;
          const pending = surface.querySelector("[data-pending]");
          if (ack === null && pending?.getClientRects().length &&
              getComputedStyle(pending).visibility === "visible") {
              ack = elapsed;
          }
          const caseStatus = document.querySelector(".st-key-studio_case_status");
          const committed = caseStatus?.innerText.split("\\n").some(text =>
              revisionLabel.test(text));
          const paintedNumber = root => {
              const quote = root.querySelector(metricSelector);
              const value = quote?.textContent.trim();
              const idle = root.querySelector(".focus-widget")
                  ?.getAttribute("aria-busy") === "false";
              return value && value !== initialMetric && idle &&
                  quote.getClientRects().length ? value : null;
          };
          let metric = committed ? paintedNumber(surface) : null;
          if (committed && !metric) {
              // A Streamlit rerun can replace the component's entire shadow root.
              const scope = document.querySelector(".st-key-studio_focus_widget") ??
                  document.querySelector(".st-key-studio_shell");
              if (scope) for (const el of [scope, ...scope.querySelectorAll("*")]) {
                  if (!el.shadowRoot || el.shadowRoot === surface) continue;
                  metric = paintedNumber(el.shadowRoot);
                  if (metric) {
                      surface = el.shadowRoot;
                      break;
                  }
              }
          }
          const ready = Boolean(metric);
          if (ready && metric === candidate) {
              stop();
              window.__studioQA.result = {
                  ack_ms: ack ?? elapsed,
                  ack_kind: ack === null ? "revision_visible" : "busy_status",
                  metric_ms: elapsed, browser_render_to_paint_ms: elapsed - readyAt,
                  metric, revision: targetRevision
              };
              return;
          }
          candidate = ready ? metric : null;
          readyAt = ready ? elapsed : null;
          requestAnimationFrame(frame);
      }
      requestAnimationFrame(frame);
  }
  window.__studioQA = {stop};
  document.addEventListener("keydown", capture, true);
}
"""


def _button(page: Page, name: str) -> Locator:
    return page.get_by_role("button", name=name, exact=True)


def _text(page: Page, label: str) -> Locator:
    return page.get_by_text(label, exact=True)


def _revision(page: Page) -> int:
    result = page.get_by_text(REVISION).first
    expect(result).to_be_visible()
    match = REVISION.search(result.inner_text())
    assert match is not None
    return int(match[1])


def _metric(page: Page) -> Locator:
    return page.locator(METRIC).first


def _wait_for_metric(page: Page, value: str) -> None:
    expect(_metric(page)).to_contain_text(value)


def _shift_field(page: Page, driver: str) -> Locator:
    # Older Streamlit briefly keeps the outgoing driver's form mounted during
    # a rerun. Match the requested driver and wait for a single current field.
    field = page.get_by_role("textbox", name=f"{SHIFT_LABEL} · {driver}", exact=True)
    expect(field).to_have_count(1)
    expect(field).to_be_visible()
    return field


def _select_driver(page: Page, name: str) -> None:
    radio = page.get_by_role("radio", name=name, exact=True)
    if not radio.is_checked():
        radio.locator("xpath=..").click()
    expect(radio).to_be_checked()
    expect(page.locator(".focus-widget")).to_have_attribute("aria-busy", "false")
    _shift_field(page, name)


def _edit(page: Page, driver: str, value: str) -> None:
    field = _shift_field(page, driver)
    field.fill(value)
    field.press("Enter")


def _open_focus(page: Page, url: str) -> None:
    page.goto(url, wait_until="domcontentloaded")
    toggle = _text(page, "Try Focus preview")
    expect(toggle).to_be_visible(timeout=30_000)
    expect(page.get_by_role("heading", name="LCONRG Focus", exact=True)).to_have_count(
        0
    )
    toggle.click()
    expect(page.get_by_role("heading", name="LCONRG Focus", exact=True)).to_be_visible(
        timeout=15_000
    )
    _wait_for_metric(page, "86.79")


def _no_wide_page(page: Page, width: int) -> None:
    offenders = """() => {
          const candidates = [
            document.documentElement,
            ...document.querySelectorAll('[data-testid="stAppViewContainer"], main')
          ];
          return candidates.filter(node => node.clientWidth > 0 &&
              node.scrollWidth - node.clientWidth > 2)
            .map(node => [node.tagName, node.dataset.testid, node.clientWidth,
                          node.scrollWidth]);
        }"""
    # Native data grids resize in a ResizeObserver callback. Require a clean
    # painted layout rather than measuring a stale desktop canvas mid-resize.
    try:
        page.wait_for_function(
            f"() => innerWidth === {width} && ({offenders})().length === 0",
            timeout=5000,
        )
    except PlaywrightTimeoutError:
        overflow = page.evaluate(offenders)
        escaping = page.evaluate(
            """() => {
              const main = document.querySelector('main');
              const limit = main.getBoundingClientRect().right;
              const format = item => {
                const [el, box, ink] = item;
                const tag = el.getAttribute('data-testid') ||
                  el.getAttribute('class')?.slice(0, 100) || el.tagName;
                return [tag, Math.round(box.left), Math.round(box.right),
                  Math.round(ink), el.clientWidth, el.scrollWidth,
                  getComputedStyle(el).overflowX,
                  el.textContent.trim().slice(0, 42)];
              };
              const boxes = [...main.querySelectorAll('*')].flatMap(el => {
                const box = el.getBoundingClientRect();
                if (!box.width || !box.height || el.closest('details:not([open])')) {
                  return [];
                }
                const ink = box.left + el.scrollWidth;
                return Math.max(box.right, ink) > limit + 2 ? [[el, box, ink]] : [];
              });
              const nodes = document.createTreeWalker(main, NodeFilter.SHOW_TEXT);
              const ink = [];
              for (let node = nodes.nextNode(); node; node = nodes.nextNode()) {
                if (!node.textContent.trim()) continue;
                const range = document.createRange();
                range.selectNodeContents(node);
                const box = range.getBoundingClientRect();
                if (box.width && box.height && box.right > limit + 2) {
                  ink.push(format([node.parentElement, box, box.right]));
                }
              }
              return {boxes: boxes.slice(-20).map(format), ink: ink.slice(-20)};
            }"""
        )
        raise AssertionError(
            f"Page-level overflow at {width} CSS pixels: {overflow}; "
            f"escaping elements: {escaping}"
        ) from None
    overflow = page.evaluate(offenders)
    assert not overflow, f"Page-level overflow at {width} CSS pixels: {overflow}"


def _exercise_edits(page: Page) -> dict[str, int]:
    base = _revision(page)
    gas = _shift_field(page, "Gas price")
    expect(gas).to_have_value("")
    gas.focus()
    # Check real keyboard traversal and use Enter to commit the edit.
    page.keyboard.press("Tab")
    page.keyboard.press("Shift+Tab")
    expect(gas).to_be_focused()
    _edit(page, "Gas price", "+25")
    _wait_for_metric(page, "98.53")
    assert _revision(page) == base + 1
    expect(page.locator(".focus-announcement")).to_have_text(
        f"Working revision {base + 1}. Whole-life cost 98.53 pounds per megawatt-hour."
    )
    assert page.locator(".focus-announcement").get_attribute("aria-live") == "polite"
    _select_driver(page, "Load factor")
    _edit(page, "Load factor", "-20")
    _wait_for_metric(page, "102.90")
    assert _revision(page) == base + 2
    _text(page, "Comparison benchmark").click()
    panel = page.get_by_test_id("stExpander").filter(has_text="Comparison benchmark")
    expect(
        panel.get_by_text(re.compile(r"Comparison benchmark:.*86\.79"))
    ).to_be_visible()
    _text(page, "Comparison benchmark").click()
    _edit(page, "Load factor", "-100")
    expect(
        page.get_by_text(re.compile(r"generation.*positive", re.I)).first
    ).to_be_visible()
    _wait_for_metric(page, "102.90")
    assert _revision(page) == base + 2
    undo = _button(page, "Undo last edit")
    if not undo.is_visible():
        _text(page, "Case options").click()
    undo.click()
    expect(
        page.get_by_text(re.compile(r"Last action:.*Discarded", re.I))
    ).to_be_visible()
    _wait_for_metric(page, "102.90")
    assert _revision(page) == base + 2
    undo.click()
    _wait_for_metric(page, "98.53")
    assert _revision(page) == base + 3
    status = page.get_by_text(re.compile(r"last action:.*restored", re.I))
    expect(status).to_be_visible()
    return {"undo_status_visible": True}


def _component_controls(page: Page) -> None:
    _select_driver(page, "Gas price")
    delivery = page.get_by_role("combobox", name="Delivery period", exact=True)
    srmc = page.locator(METRIC).nth(1)
    average = srmc.get_attribute("data-value")
    assert average is not None
    delivery.select_option("2032")
    expect(page.locator(".focus-widget")).to_have_attribute("aria-busy", "false")
    expect(srmc).not_to_have_attribute("data-value", average)
    delivery.select_option("average")
    expect(srmc).to_have_attribute("data-value", average)

    _edit_method(page, "Year range", "range")
    bulk = page.locator(".st-key-studio_profile_edits")
    expect(bulk.locator('[data-testid="stSelectbox"]')).to_have_count(2)
    bulk.get_by_text("Percentage shift", exact=True).click()
    expect(bulk.get_by_text("Shift from baseline (%)", exact=True)).to_be_visible()
    bulk.get_by_text("Flat value", exact=True).click()
    expect(bulk.get_by_text("Gas price (£/MWh HHV)", exact=True)).to_be_visible()
    field = bulk.get_by_label("Gas price (£/MWh HHV)", exact=True)
    expect(field).to_have_count(1)
    expect(field).to_be_visible()
    field.fill("45")
    _button(page, "Apply to range").click()
    _wait_for_metric(page, "121.64")
    _button(page, "Undo last change").click()
    _wait_for_metric(page, "98.53")
    _edit_method(page, "Annual values", "annual")
    expect(page.locator('[data-testid="stDataFrame"]').last).to_be_visible()
    expect(_button(page, "Apply table edits")).to_be_visible()
    _edit_method(page, "All years")
    expect(
        page.get_by_role("img", name=re.compile("working and pricing baseline"))
    ).to_be_visible()


def _edit_method(page: Page, name: str, method: str | None = None) -> None:
    choice = page.get_by_role("radio", name=name, exact=True)
    if not choice.is_checked():
        choice.locator("xpath=..").click()
    expect(choice).to_be_checked()
    if method:
        expect(
            page.locator(f'#studio-bulk-heading[data-method="{method}"]')
        ).to_be_visible()


def _open_portfolio_import(page: Page) -> Locator:
    summary = page.locator("summary").filter(has=_text(page, "Import portfolio"))
    expect(summary).to_be_visible()
    details = summary.locator("..")
    if details.get_attribute("open") is None:
        summary.focus()
        expect(summary).to_be_focused()
        page.keyboard.press("Enter")
    expect(details).to_have_attribute("open", "")
    uploader = details.get_by_test_id("stFileUploader").filter(
        has_text="Upload case JSONs and market CSVs"
    )
    expect(uploader).to_be_visible()
    return uploader.locator('input[type="file"]')


def _set_import_append(page: Page, *, enabled: bool) -> None:
    checkbox = page.get_by_role("checkbox", name="Append to loaded cases", exact=True)
    expect(checkbox).to_be_enabled()
    if checkbox.is_checked() != enabled:
        # The native checkbox supports Space even when scrolling the label
        # into view would hit another expander during a Streamlit rerender.
        checkbox.press("Space")
    expect(checkbox).to_be_checked(checked=enabled)


def _stage_replacement(page: Page) -> Locator:
    uploader = _open_portfolio_import(page)
    mapping = page.get_by_role(
        "textbox", name="Technology ID — qa-replacement__qa-reference.json", exact=True
    )
    if not mapping.is_visible():
        uploader.set_input_files(sample_upload("qa-replacement", "qa-reference"))
    expect(mapping).to_have_value("qa-replacement")
    _set_import_append(page, enabled=False)
    stage = _button(page, "Stage import")
    expect(stage).to_be_enabled()
    stage.press("Enter")
    expect(
        page.get_by_text(re.compile(r"^Ready: qa-replacement / qa-reference"))
    ).to_be_visible()
    load = _button(page, "Load selected cases")
    expect(load).to_be_enabled()
    load.press("Enter")
    confirm = _button(page, "Replace portfolio and discard working changes")
    expect(confirm).to_be_enabled()
    return confirm


def _upload_and_recover(page: Page, url: str) -> None:
    uploader = _open_portfolio_import(page)
    uploader.set_input_files(
        [
            sample_upload("qa-ccgt", "reference"),
            json_upload("qa-invalid", "qa-reference", b"{"),
        ]
    )
    # Wait for bound input values, not the browser's upload progress labels.
    ready_input_name = "Technology ID — qa-ccgt__reference.json"
    ready_input = page.get_by_role("textbox", name=ready_input_name, exact=True)
    bad_input = page.get_by_role(
        "textbox", name="Technology ID — qa-invalid__qa-reference.json", exact=True
    )
    expect(ready_input).to_have_value("qa-ccgt")
    expect(bad_input).to_have_value("qa-invalid")
    stage = _button(page, "Stage import")
    stage.press("Enter")
    expect(
        page.get_by_text(re.compile(r"qa-invalid.*Expecting property name", re.I))
    ).to_be_visible(timeout=15_000)
    expect(page.get_by_text(re.compile(r"^Ready: qa-ccgt / reference"))).to_be_visible()
    load = _button(page, "Load selected cases")
    expect(load).to_be_disabled()
    # Remove the rejected file and stage again. The AppTest suite separately
    # covers choosing a clean subset without removing rejected rows.
    name = re.compile(r"(remove|delete).*qa-invalid", re.I)
    invalid_row = page.locator('[data-testid="stFileUploaderFile"]').filter(
        has_text=re.compile(r"qa-inv", re.I)
    )
    remove = page.get_by_role("button", name=name).or_(
        invalid_row.get_by_role("button")
    )
    remove.press("Enter")
    expect(invalid_row).to_have_count(0, timeout=15_000)
    expect(bad_input).to_have_count(0, timeout=15_000)
    revision = _revision(page)
    edited = _metric(page).get_attribute("data-value")
    assert edited and "98.53" in edited
    _set_import_append(page, enabled=True)
    _button(page, "Stage import").press("Enter")
    expect(load).to_be_enabled()
    # Keyboard activation targets the settled button even while WebKit is
    # scrolling the rerendered importer into view. Keep the append assertion.
    load.press("Enter")
    expect(
        page.get_by_text(re.compile(r"Appended 1 case.*Undo history", re.I))
    ).to_be_visible(timeout=15_000)
    assert _revision(page) == revision
    expect(_metric(page)).to_have_attribute("data-value", edited)
    expect(_button(page, "Undo last edit")).to_be_enabled()
    _select_view(page, "Matrix")
    appended_case = page.get_by_role("row").filter(
        has=page.get_by_role("cell", name="Qa Ccgt", exact=True)
    )
    expect(appended_case).to_contain_text("86.79")
    _select_view(page, "Focus")
    expect(_metric(page)).to_have_attribute("data-value", edited)

    # Cancellation has to preserve the old portfolio and not simply dismiss text.
    # Stage and confirm a fresh replacement case; do not depend on retained files.
    uploader = _open_portfolio_import(page)
    previous = page.locator('[data-testid="stFileUploaderFile"]').filter(
        has_text=re.compile(r"qa-cc", re.I)
    )
    if previous.is_visible():
        previous.get_by_role("button").click()
        expect(previous).to_have_count(0)
        # The file row disappears before Streamlit clears its rendered bindings
        # and applies expanded=False. Reopen only after that reset has settled.
        old_binding = page.get_by_role(
            "textbox", name=ready_input_name, exact=True, include_hidden=True
        )
        expect(old_binding).to_have_count(0)
        expect(page.get_by_test_id("stApp")).to_have_attribute(
            "data-test-script-state", "notRunning"
        )
        expect(uploader.locator("xpath=ancestor::details[1]")).to_have_js_property(
            "open", False
        )
    replace = _stage_replacement(page)
    _button(page, "Cancel replacement").click()
    expect(replace).not_to_be_visible()
    mapping = page.get_by_role(
        "textbox", name="Technology ID — qa-replacement__qa-reference.json"
    )
    expect(mapping).to_have_value("qa-replacement")
    expect(_metric(page)).to_have_attribute("data-value", edited)
    assert _revision(page) == revision
    # Test confirmation from an independent dirty workspace rather than
    # racing the importer remount immediately after clicking Cancel.
    other = page.context.new_page()
    try:
        _open_focus(other, url)
        _edit(other, "Gas price", "+25")
        _wait_for_metric(other, "98.53")
        _stage_replacement(other).press("Enter")
        _wait_for_metric(other, "86.79")
        assert _revision(other) == 0
    finally:
        other.close()


def _choose_native(page: Page, key: str, value: str) -> None:
    # Streamlit 1.51 mounts BaseWeb options and current releases mount a RAC
    # listbox. Scope away from <option> elements in the Focus shadow component.
    widget = page.locator(f".st-key-{key}")
    combobox = widget.get_by_role("combobox")
    expect(combobox).to_be_enabled()
    baseweb = widget.locator('[data-baseweb="select"]')
    legacy = bool(baseweb.count())
    (baseweb if legacy else combobox).click()
    expect(combobox).to_have_attribute("aria-expanded", "true")
    controls = combobox.get_attribute("aria-controls")
    if controls and not legacy:
        choices = page.locator(f'[id="{controls}"]')
    elif legacy:
        choices = page.locator('[data-baseweb="popover"]:visible')
    else:
        choices = page.get_by_role("listbox").filter(visible=True)
    expect(choices).to_have_count(1)
    option = choices.get_by_role("option", name=value, exact=True)
    expect(option).to_have_count(1)
    option.click()
    expect(choices).to_be_hidden()
    if legacy:
        expect(widget).to_contain_text(value)
    else:
        expect(combobox).to_have_value(value)


def _select_view(page: Page, view: str) -> None:
    _text(page, view).click()
    expect(page.get_by_role("radio", name=view, exact=True)).to_be_checked()


def _evidence(page: Page) -> float:
    _text(page, "Show assumptions and evidence").click()
    expect(
        page.get_by_role("heading", name="Gas price curve", exact=True)
    ).to_be_visible()
    chart = page.locator('[aria-label="Vega visualization"]')
    expect(chart.locator("canvas, svg").first).to_be_visible()
    expect(
        page.get_by_text(re.compile(r"Cannot create property.*bottom"))
    ).to_have_count(0)
    _text(page, "Gas price data table").click()
    table = page.locator('[data-testid="stExpander"]').filter(
        has_text="Gas price data table"
    )
    expect(table.locator('[data-testid="stDataFrame"]')).to_be_visible()
    expect(
        _text(page, f"Evidence from working revision R{_revision(page):02d}")
    ).to_be_visible()
    _text(page, "Show annual cash flows").click()
    with page.expect_download() as downloaded:
        page.get_by_role(
            "button", name=re.compile(r"Download revision .* cash flows CSV")
        ).click()
    rows = list(csv.DictReader(io.StringIO(downloaded.value.path().read_text("utf-8"))))
    assert rows and rows[0]["discounted_cost_gbp"]
    pv_cost = sum(float(row["discounted_cost_gbp"]) for row in rows)
    pv_mwh = sum(float(row["discounted_generation_mwh"]) for row in rows)
    ratio = pv_cost / pv_mwh
    assert f"{ratio:,.2f}" in _metric(page).inner_text()
    return ratio


def _matrix(page: Page) -> None:
    _button(page, "Inspect in Matrix").click()
    expect(
        page.get_by_role("heading", name="Technology × scenario matrix")
    ).to_be_visible()
    expect(page.get_by_text("Selected-scenario comparison", exact=True)).to_be_visible()
    page.set_viewport_size({"width": 320, "height": 850})
    tables = page.locator('[data-testid="stDataFrame"]')
    before = tables.count()
    _text(page, "Show full scenario grid").click()
    expect(
        page.get_by_text(re.compile(r"^Full scenario grid · .*£/MWh"))
    ).to_be_visible()
    expect(tables).to_have_count(before + 1)
    _no_wide_page(page, 320)
    page.set_viewport_size({"width": 1440, "height": 900})


def _brief(page: Page, url: str) -> None:
    _select_view(page, "Brief")
    freeze = _button(page, "Freeze current revision")
    note = page.get_by_role("textbox", name="Decision context (optional)")
    expect(note).to_be_visible()
    first_line = "QA decision: hold the existing sensitivity."
    second_line = "Second line: preserve the assumptions."
    first_note = f"{first_line}\n{second_line}"
    note.press_sequentially(first_line)
    note.press("Enter")
    note.press_sequentially(second_line)
    expect(note).to_have_value(first_note)
    note.press("Tab")
    download = _button(page, "Download printable brief")
    expect(download).not_to_be_visible()
    freeze.click()
    with page.expect_download() as downloaded:
        download.click()
    contents = downloaded.value.path().read_text(encoding="utf-8")
    for line in first_note.splitlines():
        assert line in contents
    expect(
        page.get_by_text(first_note.splitlines()[1], exact=False).last
    ).to_be_visible()
    _text(page, "Technical exports").click()
    with page.expect_download() as replay:
        _button(page, "Download replay snapshot").click()
    replay_data = replay.value.path().read_bytes()
    payload = json.loads(replay_data)["payload"]
    assert payload["context"] == first_note
    assert abs(payload["active"]["result"]["lcoe"] - 98.53) < 0.01
    _select_view(page, "Focus")
    _select_driver(page, "Gas price")
    _edit(page, "Gas price", "+40")
    expect(_metric(page)).not_to_contain_text("98.53")
    _select_view(page, "Brief")
    expect(
        page.get_by_text(
            re.compile(r"frozen file doesn.t match this working revision", re.I)
        ).first
    ).to_be_visible()
    expect(download).not_to_be_visible()
    stale = page.get_by_role("button", name=re.compile(r"^Download frozen R\d+$"))
    with page.expect_download() as old:
        stale.click()
    assert old.value.path().read_text(encoding="utf-8") == contents
    note.fill("QA decision: update the sensitivity for committee.")
    freeze.click()
    with page.expect_download() as second:
        download.click()
    regenerated = second.value.path().read_text(encoding="utf-8")
    assert "QA decision: update the sensitivity for committee." in regenerated
    assert regenerated != contents
    _reopen_replay(page, url, replay_data)
    _select_view(page, "Focus")
    _button(page, "Undo last edit").click()
    _wait_for_metric(page, "98.53")
    stand_alone = page.context.new_page()
    try:
        stand_alone.set_viewport_size({"width": 390, "height": 850})
        stand_alone.set_content(contents)
        expect(
            stand_alone.get_by_role("heading", name="Key effective assumptions")
        ).to_be_visible()
        expect(
            stand_alone.get_by_text("Ledger reconciliation", exact=True)
        ).to_be_visible()
        expect(
            stand_alone.get_by_text("Frozen cost readout", exact=True)
        ).to_be_visible()
        expect(
            stand_alone.get_by_text("Dispatch cost · SRMC", exact=True)
        ).to_be_visible()
        expect(stand_alone.get_by_text(re.compile(r"SHA-256")).first).to_be_visible()
        _no_wide_page(stand_alone, 390)
        if (
            stand_alone.context.browser
            and stand_alone.context.browser.browser_type.name == "chromium"
        ):
            pdf = stand_alone.pdf(
                format="A4", prefer_css_page_size=True, print_background=True
            )
            assert pdf.startswith(b"%PDF")
    finally:
        stand_alone.close()


def _reopen_replay(page: Page, url: str, data: bytes) -> None:
    browser = page.context.browser
    assert browser
    replay_context = browser.new_context(viewport={"width": 1440, "height": 900})
    try:
        replay = replay_context.new_page()
        _open_focus(replay, url)
        _select_view(replay, "Brief")
        _text(replay, "Reproduce a frozen case").click()
        expect(
            replay.get_by_text("It does not restore", exact=False).first
        ).to_be_visible()
        uploader = replay.locator('[data-testid="stFileUploader"]').filter(
            has_text="Replay snapshot JSON"
        )
        uploader.locator('input[type="file"]').set_input_files(
            {
                "name": "frozen-replay.json",
                "mimeType": "application/json",
                "buffer": data,
            }
        )
        _button(replay, "Open frozen case in Focus").click()
        _wait_for_metric(replay, "98.53")
        expect(replay.get_by_role("radio", name="Gas price", exact=True)).to_have_count(
            0
        )
        expect(
            replay.get_by_role("radio", name="Load factor", exact=True)
        ).to_be_visible()
    finally:
        replay_context.close()


def _studio_hierarchy(page: Page, width: int) -> None:
    expect(page.locator(".st-key-studio_shell")).to_have_css(
        "background-color", "rgb(245, 243, 235)"
    )
    expect(page.locator(".studio-readout")).to_have_css(
        "background-color", "rgb(255, 255, 255)"
    )
    assert page.locator(".studio-quote-number strong").first.evaluate(
        "el => parseFloat(getComputedStyle(el).fontSize)"
    ) > page.locator(".studio-quote-number strong").nth(1).evaluate(
        "el => parseFloat(getComputedStyle(el).fontSize)"
    )
    metric = _metric(page).bounding_box()
    edits = page.get_by_role(
        "heading", name="Edit assumptions", exact=True
    ).bounding_box()
    expect(
        page.get_by_role("heading", name="Generation cost · Reference")
    ).to_be_visible()
    comparison = page.locator(".studio-field").bounding_box()
    assert metric is not None and edits is not None and comparison is not None
    assert metric["y"] < edits["y"]
    if width == 1440:
        assert edits["x"] < comparison["x"]
        assert abs(edits["y"] - comparison["y"]) < 24
    elif width in (320, 390):
        assert edits["y"] < comparison["y"]
    if width in (651, 700, 768):
        support_folds = page.locator(".quote:not(.hero) summary")
        expect(support_folds).to_have_count(2)
        top = [fold.bounding_box() for fold in support_folds.all()]
        assert all(box is not None for box in top)
        assert (
            max(box["y"] for box in top if box) - min(box["y"] for box in top if box)
            <= 2
        ), (width, top)
    if width == 1440:
        prices = page.locator(METRIC).all()
        assert len(prices) == 3
        boxes = [p.bounding_box() for p in prices]
        assert all(b is not None for b in boxes)
        assert max(b["y"] for b in boxes if b) - min(b["y"] for b in boxes if b) < 8

        folds = page.locator(".studio-readout summary").all()
        assert len(folds) == 3
        fold_boxes = [fold.bounding_box() for fold in folds]
        assert all(box is not None for box in fold_boxes)
        assert (
            max(box["y"] for box in fold_boxes if box)
            - min(box["y"] for box in fold_boxes if box)
            < 8
        )
    elif width in (320, 390):
        technology = page.locator(".st-key-studio_technology").get_by_role("combobox")
        expect(technology).to_be_visible()
        control = page.locator(
            ".st-key-studio_technology :is([data-baseweb='select'] > div, "
            ".react-aria-ComboBox > [role='group'])"
        ).bounding_box()
        target = _button(page, "Edit assumptions").bounding_box()
        assert control is not None and target is not None
        assert target["height"] >= 40
        assert control["height"] >= 44
        assert control["width"] >= 110
        options = _text(page, "Case options").bounding_box()
        assert options and options["width"] >= 65


def _focus_jump(page: Page) -> None:
    page.set_viewport_size({"width": 390, "height": 780})
    jump = _button(page, "Edit assumptions")
    page.get_by_test_id("stMain").evaluate("el => el.scrollTop = 0")
    expect(_metric(page)).to_be_in_viewport()
    expect(jump).to_be_in_viewport()
    jump.focus()
    jump.press("Enter")
    editor = page.locator("#assumptions")
    expect(editor).to_be_focused()
    expect(editor).to_be_in_viewport()
    back = _button(page, "Back to result")
    back.focus()
    back.press("Enter")
    result = page.locator("#focus-result")
    expect(result).to_be_focused()
    expect(result).to_be_in_viewport()
    _no_wide_page(page, 390)
    page.set_viewport_size({"width": 1440, "height": 900})


def _pricing_folds(page: Page) -> None:
    readout = page.locator(".studio-readout")
    assert readout.evaluate("el => el.getRootNode() instanceof ShadowRoot")
    folds = readout.locator("summary")
    expect(folds).to_have_count(3)
    for fold in folds.all():
        fold.click()
        expect(fold).to_have_css("background-color", "rgb(255, 255, 255)")
        expect(fold).to_have_css("color", "rgb(19, 101, 79)")
    groups = readout.locator(".breakdown")
    expect(groups).to_have_count(3)
    for group in groups.all():
        expect(group).to_have_css("padding-left", "0px")
        values = group.locator("dd").all_text_contents()
        assert values and all(re.fullmatch(r"[−-]?[\d,]+\.\d{2}", v) for v in values)
        first = group.locator("dt").first.bounding_box()
        box = group.bounding_box()
        assert first and box and abs(first["x"] - box["x"]) < 2
    page.set_viewport_size({"width": 320, "height": 900})
    _no_wide_page(page, 320)
    for fold in folds.all():
        fold.click()
    page.set_viewport_size({"width": 1440, "height": 900})


def smoke(page: Page, url: str) -> dict[str, Any]:
    """Assert golden edits, keyboard activation, reflow, and upload recovery."""
    dark_page = page.context.new_page()
    try:
        dark_page.emulate_media(color_scheme="dark")
        _open_focus(dark_page, url)
        _pricing_folds(dark_page)
    finally:
        dark_page.close()
    _open_focus(page, url)
    for width in WIDTHS:
        page.set_viewport_size({"width": width, "height": 900})
        # Wait for a paint at the new responsive width, not a fixed sleep.
        page.evaluate(
            "() => new Promise(ok => requestAnimationFrame("
            "() => requestAnimationFrame(ok)))"
        )
        _no_wide_page(page, width)
        _studio_hierarchy(page, width)
    _focus_jump(page)
    details = _exercise_edits(page)
    _component_controls(page)
    ledger = _evidence(page)
    _matrix(page)
    _brief(page, url)
    _select_view(page, "Focus")
    _wait_for_metric(page, "98.53")
    _upload_and_recover(page, url)
    return {
        "reflow_widths_css_px": WIDTHS,
        "expanded_breakdowns_dark_mode": True,
        "upload_recovery": True,
        "ledger_ratio_gbp_per_mwh": ledger,
        "matrix_reflow": True,
        "brief_390px": True,
        "brief_snapshot_remains_immutable_when_stale": True,
        "brief_rationale_print_and_replay": True,
        "keyboard_result_editor_round_trip": True,
        **details,
    }


def _wait_for_seed(page: Page, url: str) -> tuple[float, float]:
    started = perf_counter()
    page.goto(url, wait_until="domcontentloaded")
    marker = page.get_by_text(re.compile(r"QA fixture: 10 technologies × 8 scenarios;"))
    expect(marker).to_be_attached(timeout=30_000)
    expect(_metric(page)).to_be_visible(timeout=30_000)
    match = re.search(r"([\d.]+) ms", marker.inner_text())
    assert match is not None
    return float(match[1]), (perf_counter() - started) * 1000


def _rtt(page: Page) -> float:
    result = page.evaluate(
        """async () => {
          const values = [];
          for (let i = 0; i < 5; i++) {
            const start = performance.now();
            const url = new URL("_stcore/health", location.href);
            const response = await fetch(url, {cache: "no-store"});
            if (!response.ok) throw new Error("Health probe: " + response.status);
            await response.text();
            values.push(performance.now() - start);
          }
          return values;
        }"""
    )
    return statistics.median(result)


def _timed_edit(page: Page, driver: str, value: str) -> dict[str, Any]:
    number = _metric(page).locator("strong")
    previous = number.inner_text().strip()
    future = _revision(page) + 1
    spin = _shift_field(page, driver)
    expect(page.locator(".focus-widget")).to_have_attribute("aria-busy", "false")
    spin.fill(value)
    expect(spin).to_have_value(value)
    page.evaluate(
        TIMING,
        {
            "fieldLabel": f"{SHIFT_LABEL} · {driver}",
            "targetRevision": future,
            "metricSelector": f"{METRIC} strong",
        },
    )
    spin.press("Enter")
    page.wait_for_function("window.__studioQA?.result !== undefined", timeout=30_000)
    result = page.evaluate("window.__studioQA.result")
    evidence = page.get_by_text(
        f"Evidence from working revision R{future:02d}", exact=True
    )
    expect(evidence).to_be_visible()
    assert result["revision"] == future == _revision(page)
    assert result["metric"] == number.inner_text().strip() != previous, (
        result,
        number.inner_text(),
        previous,
    )
    expect(
        page.get_by_role("heading", name=re.compile(r"^Generation cost · "))
    ).to_be_visible()
    selected = page.locator(".studio-field .selected strong")
    expect(selected).to_have_text(result["metric"])
    return result


def _profile(
    page: Page, scope: tuple[str, str, str], count: int, input_pattern: str
) -> dict[str, Any]:
    driver, first, second = scope
    _select_driver(page, driver)
    for value in (first, second, first):
        _timed_edit(page, driver, value)
    if input_pattern == "novel":
        # No overlap with the warm-up values (-5/+5 or +15/+25).
        inputs = [f"{-30 + i * 24 / count:.5f}" for i in range(count)]
    else:
        inputs = [second if i % 2 == 0 else first for i in range(count)]
    samples = []
    for value in inputs:
        row = _timed_edit(page, driver, value)
        pattern = re.compile(rf"^QA apply revision {row['revision']}: ([\d.]+) ms$")
        marker = page.get_by_text(pattern)
        expect(marker).to_be_attached()
        match = pattern.fullmatch(marker.inner_text())
        assert match is not None
        row["input"] = value
        row["workspace_apply_ms"] = float(match[1])
        # Elapsed durations can be subtracted across clocks. This complement
        # includes browser submission, callback/render, transport and paint.
        remainder = row["metric_ms"] - row["workspace_apply_ms"]
        assert remainder >= 0
        row["outside_workspace_apply_ms"] = remainder
        phases = re.compile(
            rf"^QA phases revision {row['revision']}: callback ([\d.]+) ms, "
            r"Focus handoff ([\d.]+) ms, rerun ([\d.]+) ms$"
        )
        phase_marker = page.get_by_text(phases)
        expect(phase_marker).to_be_attached()
        timing = phases.fullmatch(phase_marker.inner_text())
        assert timing is not None
        callback, focus_handoff, rerun = map(float, timing.groups())
        assert row["workspace_apply_ms"] <= callback
        assert focus_handoff <= rerun
        row["server_callback_ms"] = callback
        row["server_rerun_to_focus_ms"] = focus_handoff
        row["server_rerun_ms"] = rerun
        # Tail rendering can overlap client work, so account only for the
        # server time before Focus handoff when computing the residual.
        row["transport_residual_ms"] = (
            row["metric_ms"]
            - callback
            - focus_handoff
            - row["browser_render_to_paint_ms"]
        )
        samples.append(row)
    metrics = (
        ("visible_ack_ms", "ack_ms"),
        ("active_metric_ms", "metric_ms"),
        ("workspace_apply_ms", "workspace_apply_ms"),
        ("outside_workspace_apply_ms", "outside_workspace_apply_ms"),
        ("server_callback_ms", "server_callback_ms"),
        ("server_rerun_to_focus_ms", "server_rerun_to_focus_ms"),
        ("server_rerun_ms", "server_rerun_ms"),
        ("browser_render_to_paint_ms", "browser_render_to_paint_ms"),
        ("transport_residual_ms", "transport_residual_ms"),
    )
    return {
        "samples": samples,
        **{
            label: _percentiles([row[key] for row in samples]) for label, key in metrics
        },
    }


def _percentiles(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(statistics.median(values), 2),
        "p95": round(sorted(values)[ceil(len(values) * 0.95) - 1], 2),
        "max": round(max(values), 2),
    }


def benchmark(
    page: Page, url: str, browser: Browser, count: int, input_pattern: str
) -> dict[str, Any]:
    """Measure two edit scopes through the real UI under the seeded fixture."""
    staged, ready = _wait_for_seed(page, url)
    expect(_metric(page)).to_be_visible()
    _text(page, "Show assumptions and evidence").click()
    expect(
        _text(page, f"Evidence from working revision R{_revision(page):02d}")
    ).to_be_visible()
    case_only = _profile(page, ("Load factor", "-5", "+5"), count, input_pattern)
    shared = _profile(page, ("Gas price", "+15", "+25"), count, input_pattern)
    return {
        "input_pattern": input_pattern,
        "workload": "10 technologies × 8 scenarios; 8 fuelled technologies",
        "browser": browser.version,
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "health_probe_rtt_median_ms": round(_rtt(page), 2),
        "cold_staged_import_server_ms": staged,
        "cold_navigation_to_marker_browser_ms": round(ready, 2),
        "targets_ms_not_assumed": {"visible_ack_p95": 100, "active_metric_p95": 250},
        "case_only": case_only,
        "shared_scenario": shared,
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "benchmark"])
    parser.add_argument("--base-url", default="http://127.0.0.1:8502")
    parser.add_argument("--browser", default="chromium", choices=["chromium", "webkit"])
    parser.add_argument("--executable", help="Optional compatible browser binary")
    parser.add_argument(
        "--edits", default=50, type=int, help="Measured edits per scope"
    )
    parser.add_argument(
        "--input-pattern", choices=["warmed", "novel"], default="warmed"
    )
    parser.add_argument("--out", default="studio-qa-artifacts", type=Path)
    args = parser.parse_args()
    if args.edits < 50:
        parser.error("--edits must be at least 50 per scope")
    return args


def main() -> None:
    """Launch an isolated browser and preserve screenshots/traces on failure."""
    args = _arguments()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        engine = getattr(playwright, args.browser)
        browser = engine.launch(executable_path=args.executable)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        tracing = args.mode == "smoke"
        if tracing:
            context.tracing.start(screenshots=True, snapshots=True, sources=True)
        page = context.new_page()
        page.set_default_timeout(15_000)
        try:
            result = (
                smoke(page, args.base_url)
                if args.mode == "smoke"
                else benchmark(
                    page, args.base_url, browser, args.edits, args.input_pattern
                )
            )
        except Exception:
            # A renderer failure may also prevent artifact collection. Do not
            # hide the failed assertion or browser exception behind a screenshot.
            with suppress(Error):
                page.screenshot(
                    path=args.out / f"{args.mode}-failure.png", full_page=True
                )
            if tracing:
                with suppress(Error):
                    context.tracing.stop(path=args.out / f"{args.mode}-trace.zip")
            raise
        else:
            if tracing:
                context.tracing.stop()
            output = json.dumps(result, indent=2)
            (args.out / f"{args.mode}.json").write_text(output + "\n", encoding="utf-8")
            print(output, file=sys.stdout)
        finally:
            browser.close()


if __name__ == "__main__":
    main()

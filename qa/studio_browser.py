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
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Any

from playwright.sync_api import Browser, Locator, Page, expect, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from qa.studio_data import json_upload, sample_upload

METRIC = ".studio-quote-number"
REVISION = re.compile(r"^Working revision (\d+)(?:$| ·)")
WIDTHS = (320, 390, 768, 1440)
SHIFT_LABEL = "All-year shift (%)"

# Start at Enter in the browser; exclude Python polling time.
TIMING = """
({target, initialMetric, targetRevision, metricSelector}) => {
  window.__studioQA?.stop?.();
  let started, ack = null, observing = true;
  const surface = target.getRootNode();
  const signalled = node => node.getClientRects().length > 0 &&
      getComputedStyle(node).visibility === "visible";
  const status = () => {
      const pending = surface.querySelector('[data-pending]');
      return pending && signalled(pending);
  };
  const observer = new MutationObserver(check);
  function stop() {
      observing = false;
      observer.disconnect();
      document.removeEventListener("keydown", capture, true);
  }
  function capture(event) {
      if (!event.composedPath().includes(target) || event.key !== "Enter") return;
      started = performance.now();
      const options = {subtree: true, childList: true,
                       attributes: true, characterData: true};
      observer.observe(document.body, options);
      observer.observe(target.getRootNode(), options);
  }
  function check() {
      if (!observing || started === undefined) return;
      const metric = surface.querySelector(metricSelector)?.innerText.trim();
      const revision = new RegExp(
          `(?:^|\\n)Working revision ${targetRevision}(?:$| ·|\\n)`
      ).test(document.body.innerText);
      const didUpdate = metric && metric !== initialMetric && revision;
      if (ack === null && status()) {
          requestAnimationFrame(() => {
              if (ack === null && status()) {
                  ack = {ms: performance.now() - started, kind: "busy_status"};
              }
          });
      }
      if (didUpdate) {
          stop();
          requestAnimationFrame(() => requestAnimationFrame(() => {
              const elapsed = performance.now() - started;
              window.__studioQA.result = {
                  ack_ms: ack?.ms ?? elapsed,
                  ack_kind: ack?.kind ?? "revision_visible",
                  metric_ms: elapsed, metric, revision: targetRevision
              };
          }));
      }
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
    _text(page, "Pinned comparator").click()
    expect(page.get_by_text(re.compile(r"Pinned comparator:.*86\.79"))).to_be_visible()
    _text(page, "Pinned comparator").click()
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

    _text(page, "Edit a year range").click()
    range_editor = page.locator('[data-testid="stExpander"]').filter(
        has_text="Edit a year range"
    )
    years = range_editor.locator('[data-testid="stSelectbox"]')
    expect(years).to_have_count(2)
    for year in years.all():
        expect(year).to_be_visible()
    field = range_editor.locator('[data-testid="stNumberInput"] input')
    field.fill("45")
    _button(page, "Apply to range").click()
    expect(_metric(page)).not_to_contain_text("98.53")
    _button(page, "Undo last edit").click()
    _wait_for_metric(page, "98.53")
    _text(page, "Edit annual profile").click()
    profile = page.locator('[data-testid="stExpander"]').filter(
        has_text="Edit annual profile"
    )
    expect(profile.locator('[data-testid="stDataFrame"]')).to_be_visible()
    expect(_button(page, "Apply table edits")).to_be_visible()
    expect(
        page.get_by_role("img", name=re.compile("working and pricing baseline"))
    ).to_be_visible()


def _upload_and_recover(page: Page) -> None:
    uploader = page.locator('[data-testid="stFileUploader"]').filter(
        has_text="Upload case JSONs and market CSVs"
    )
    if not uploader.is_visible():
        _text(page, "Import portfolio").click()
    expect(uploader).to_be_visible()
    uploader = uploader.locator('input[type="file"]')
    uploader.set_input_files(
        [
            sample_upload("qa-ccgt", "qa-reference"),
            json_upload("qa-invalid", "qa-reference", b"{"),
        ]
    )
    # The upload list is painted before the backend receives the full batch.
    # Wait for both server-generated mapping rows before staging.
    request_rows = page.get_by_text(
        re.compile(r"^Technology ID — qa-(?:ccgt|invalid)__qa-reference\.json$")
    )
    expect(request_rows).to_have_count(2)
    _button(page, "Stage import").click()
    expect(
        page.get_by_text(re.compile(r"Expecting property name", re.I))
    ).to_be_visible(timeout=15_000)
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
    remove.click()
    expect(
        page.get_by_role("textbox", name=re.compile(r"Technology ID.*qa-invalid"))
    ).to_have_count(0)
    _button(page, "Stage import").click()
    expect(load).to_be_enabled()
    load.click()
    _wait_for_metric(page, "86.79")


def _select_view(page: Page, view: str) -> None:
    _text(page, view).click()
    expect(page.get_by_role("radio", name=view, exact=True)).to_be_checked()


def _evidence(page: Page) -> float:
    _text(page, "Show assumptions and evidence").click()
    expect(page.get_by_text("Gas price curve", exact=False).first).to_be_visible()
    _text(page, "Gas price data table").click()
    table = page.locator('[data-testid="stExpander"]').filter(
        has_text="Gas price data table"
    )
    expect(table.locator('[data-testid="stDataFrame"]')).to_be_visible()
    expect(
        _text(page, f"Evidence from working revision {_revision(page)}")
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
    expect(page.get_by_text(re.compile(r"^Full scenario grid · £/MWh"))).to_be_visible()
    expect(tables).to_have_count(before + 1)
    _no_wide_page(page, 320)
    page.set_viewport_size({"width": 1440, "height": 900})


def _brief(page: Page) -> None:
    _select_view(page, "Brief")
    freeze = _button(page, "Freeze this revision")
    if not freeze.is_visible():
        _text(page, "Decision Brief").click()
    freeze.click()
    with page.expect_download() as downloaded:
        _button(page, "Download printable brief").click()
    contents = downloaded.value.path().read_text(encoding="utf-8")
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
        exact = (
            page.locator('[data-testid="stExpander"]')
            .filter(has_text="Edit annual profile")
            .locator("summary")
        )
        target = exact.bounding_box()
        assert control is not None and target is not None
        assert target["height"] >= 40
        assert control["height"] >= 44
        assert control["width"] >= 110
        options = _text(page, "Case options").bounding_box()
        assert options and options["width"] >= 65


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
    details = _exercise_edits(page)
    _component_controls(page)
    ledger = _evidence(page)
    _matrix(page)
    _brief(page)
    _select_view(page, "Focus")
    _wait_for_metric(page, "98.53")
    _upload_and_recover(page)
    return {
        "reflow_widths_css_px": WIDTHS,
        "expanded_breakdowns_dark_mode": True,
        "upload_recovery": True,
        "ledger_ratio_gbp_per_mwh": ledger,
        "matrix_reflow": True,
        "brief_390px": True,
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
    previous = _metric(page).inner_text().strip()
    future = _revision(page) + 1
    spin = _shift_field(page, driver)
    spin.fill(value)
    page.evaluate(
        TIMING,
        {
            "target": spin.element_handle(),
            "initialMetric": previous,
            "targetRevision": future,
            "metricSelector": METRIC,
        },
    )
    spin.press("Enter")
    page.wait_for_function("window.__studioQA?.result !== undefined", timeout=30_000)
    result = page.evaluate("window.__studioQA.result")
    evidence = page.get_by_text(f"Evidence from working revision {future}", exact=True)
    expect(evidence).to_be_visible()
    assert result["revision"] == future == _revision(page)
    assert result["metric"] == _metric(page).inner_text().strip() != previous
    expect(
        page.get_by_role("heading", name=re.compile(r"^Generation cost · "))
    ).to_be_visible()
    selected = page.locator(".studio-field .selected strong")
    expect(selected).to_have_text(result["metric"].split("£", 1)[0].strip())
    return result


def _profile(page: Page, scope: tuple[str, str, str], count: int) -> dict[str, Any]:
    driver, first, second = scope
    _select_driver(page, driver)
    for value in (first, second, first):
        _timed_edit(page, driver, value)
    samples = [
        _timed_edit(page, driver, second if i % 2 == 0 else first) for i in range(count)
    ]
    return {
        "samples": samples,
        "visible_ack_ms": _percentiles([row["ack_ms"] for row in samples]),
        "active_metric_ms": _percentiles([row["metric_ms"] for row in samples]),
    }


def _percentiles(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(statistics.median(values), 2),
        "p95": round(sorted(values)[ceil(len(values) * 0.95) - 1], 2),
    }


def benchmark(page: Page, url: str, browser: Browser, count: int) -> dict[str, Any]:
    """Measure two edit scopes through the real UI under the seeded fixture."""
    staged, ready = _wait_for_seed(page, url)
    expect(_metric(page)).to_be_visible()
    _text(page, "Show assumptions and evidence").click()
    case_only = _profile(page, ("Load factor", "-5", "+5"), count)
    shared = _profile(page, ("Gas price", "+15", "+25"), count)
    return {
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
                else benchmark(page, args.base_url, browser, args.edits)
            )
        except Exception:
            page.screenshot(path=args.out / f"{args.mode}-failure.png", full_page=True)
            if tracing:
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

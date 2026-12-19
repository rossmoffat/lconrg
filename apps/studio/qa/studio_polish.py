"""Verify Studio pricing attribution, refresh recovery, source and mobile polish."""

# ruff: noqa: S101 -- executable acceptance test, not production code.
import argparse
import json
import re
from contextlib import suppress
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Error, Locator, Page, expect, sync_playwright

from qa.studio_browser import (
    _button,
    _choose_native,
    _edit,
    _metric,
    _no_wide_page,
    _open_focus,
    _revision,
    _select_driver,
    _select_view,
    _shift_field,
    _text,
)

CONTRAST = """async (element, onLight) => {
const measure = () => {
  const rgb = colour => colour.match(/[-.0-9]+/g)?.map(Number) || [];
  const ancestors = [];
  let current = element;
  const walked = new Set();
  while (current && !walked.has(current)) {
    walked.add(current);
    ancestors.unshift(current);
    current = current.parentElement || current.getRootNode().host;
  }
  let under = [255, 255, 255];
  for (const ancestor of ancestors) {
    const paint = getComputedStyle(ancestor).backgroundColor;
    const [r, g, b, alpha = 1] = rgb(paint);
    if (r !== undefined) under = [r, g, b].map((v, i) => alpha*v+(1-alpha)*under[i]);
  }
  const lum = values => values.slice(0, 3).map(v => v / 255)
    .map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4)
    .reduce((x, y, i) => x + y * [.2126, .7152, .0722][i], 0);
  const bg = lum(under);
  const fg = lum(rgb(getComputedStyle(element).color));
  return {background: bg, contrast: (Math.max(bg, fg)+.05)/(Math.min(bg, fg)+.05)};
};
  // WebKit can paint the new view before Streamlit inserts its style block.
  // Wait for the actual measured palette, never treating visibility as proof.
  const deadline = performance.now() + 4000;
  let result = measure();
  while (performance.now() < deadline &&
         (result.contrast < 4.5 || (onLight && result.background <= 0.55))) {
    await new Promise(resolve => setTimeout(resolve, 30));
    result = measure();
  }
  return result;
}"""


def _readable(node: Locator, *, on_light: bool = True) -> dict[str, float]:
    expect(node).to_be_visible()
    colours = node.evaluate(CONTRAST, on_light)
    assert colours["contrast"] >= 4.5, colours
    if on_light:
        assert colours["background"] > 0.55, colours
    return colours


def _enter_dark(page: Page, url: str) -> None:
    page.emulate_media(color_scheme="dark")
    page.goto(url, wait_until="domcontentloaded")
    classic = page.get_by_role("heading", name="LCOE Scenario Lab", exact=True)
    classic_background = _readable(classic, on_light=False)["background"]
    assert classic_background < 0.25, classic_background
    _open_focus(page, url)
    _readable(page.get_by_role("heading", name="LCONRG Focus", exact=True))


def _return_to_classic(page: Page) -> None:
    heading = page.get_by_role("heading", name="LCOE Scenario Lab", exact=True)
    focus_heading = page.get_by_role("heading", name="LCONRG Focus", exact=True)
    assert {"preview", "view", "workspace"} <= parse_qs(urlsplit(page.url).query).keys()
    _text(page, "Try Focus preview").click()
    expect(heading).to_be_visible()
    expect(focus_heading).to_have_count(0)
    expect(page.get_by_test_id("stMetricValue").first).to_have_text("£83.46/MWh")
    page.wait_for_function(
        """() => {
          const query = new URLSearchParams(location.search);
          return !["preview", "view", "workspace"].some(key => query.has(key));
        }"""
    )
    page.reload(wait_until="domcontentloaded")
    expect(heading).to_be_visible()
    expect(page.get_by_test_id("stMetricValue").first).to_have_text("£83.46/MWh")
    expect(focus_heading).to_have_count(0)


def _case_options(page: Page) -> None:
    menu = _button(page, "Case options")
    # Streamlit 1.51 does not give the native combobox the same accessible
    # name as current releases; measure the keyed widget container itself.
    tech = page.locator('.st-key-studio_case_select [data-testid="stSelectbox"]').first
    original = tech.bounding_box()
    assert original is not None
    menu.click()
    action = _button(page, "Set as comparison benchmark")
    _readable(action)
    after = tech.bounding_box()
    assert after is not None
    assert abs(after["y"] - original["y"]) <= 2
    page.get_by_role("heading", name="LCONRG Focus", exact=True).click()
    expect(action).not_to_be_visible()


def _expect_revision(page: Page, revision: int) -> None:
    expect(
        page.get_by_text(re.compile(rf"^Working revision R?0*{revision}(?:$| ·)")).first
    ).to_be_visible()


def _input_and_restore(page: Page) -> tuple[int, str]:
    base = _revision(page)
    gas = _shift_field(page, "Gas price")
    expect(gas).to_have_value("")
    gas.press("Enter")
    expect(_text(page, "Enter a percentage shift before applying.")).to_be_visible()
    assert _revision(page) == base
    drivers = page.get_by_role("radiogroup", name="Assumption", exact=True)
    for name, unit in (
        ("Gas price", "£/MWh HHV"),
        ("Carbon price", "£/tCO₂"),
        ("Load factor", "%"),
    ):
        choice = drivers.get_by_role("radio", name=name, exact=True)
        expect(choice.locator("xpath=..").locator("strong")).to_contain_text(unit)
    _edit(page, "Gas price", "+20")
    _expect_revision(page, base + 1)
    expect(_metric(page)).to_contain_text("96.18")
    _select_driver(page, "Load factor")
    _edit(page, "Load factor", "-10")
    _expect_revision(page, base + 2)
    # The native revision caption can paint before the shadow readout rerenders.
    expect(_metric(page)).to_have_attribute("data-value", "£98.12/MWh")
    value = _metric(page).get_attribute("data-value")
    assert value
    parameters = parse_qs(urlsplit(page.url).query)
    assert parameters.get("preview") == ["focus"]
    assert parameters.get("view") == ["focus"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{24,64}", parameters["workspace"][0])
    assert not {"gas", "load", "case", "technology", "price"} & parameters.keys()
    page.reload(wait_until="domcontentloaded")
    expect(_metric(page)).to_have_attribute("data-value", value)
    _expect_revision(page, base + 2)
    expect(page.get_by_text(re.compile(r"Draft restored", re.I)).first).to_be_visible()
    return base + 2, value


def _signed_pounds(value: str) -> Decimal:
    match = re.search(r"([+−-]?)\s*£?\s*([0-9][\d,]*\.\d{2})", value)
    assert match is not None, value
    sign = "-" if match[1] in {"-", "−"} else ""
    return Decimal(sign + match[2].replace(",", ""))


def _attribution(page: Page) -> Decimal:
    section = page.locator(".bridge > section").filter(has_text="What moved?")
    expect(section).to_be_visible()
    expect(section.locator(".movement-summary")).to_be_visible()
    details = section.get_by_text("Show attribution details", exact=True)
    details.click()
    content = section.inner_text()
    attribution = re.search(
        r"(?m)^Gas price:\s*([^·]+)·\s*Load factor:\s*([^·]+)·\s*"
        r"Total vs baseline:\s*([^\n]+)",
        content,
    )
    assert attribution is not None, content
    gas, load, total = map(_signed_pounds, attribution.groups())
    assert gas + load == total
    anchors = re.search(r"LCOE: Baseline (£[\d,.]+) → Working (£[\d,.]+)", content)
    assert anchors is not None, content
    assert _signed_pounds(anchors[2]) - _signed_pounds(anchors[1]) == total
    pill = page.locator(".studio-readout .hero .movement").first
    _readable(pill)
    assert _signed_pounds(pill.inner_text()) == total
    return total


def _axis_domains(page: Page) -> dict[str, list[float]]:
    domains = {}
    expected = {"Gas price": 28 * 1.2 * 1.30, "Carbon price": 65 * 1.30}
    for driver in ("Gas price", "Carbon price", "Load factor"):
        _select_driver(page, driver)
        chart = page.locator('svg[role="img"][data-axis-min][data-axis-max]').first
        expect(chart).to_be_visible()
        low = float(chart.get_attribute("data-axis-min") or "nan")
        high = float(chart.get_attribute("data-axis-max") or "nan")
        assert low == 0, (driver, low)
        if driver == "Load factor":
            assert high in {1, 100}, (driver, high)
        else:
            assert abs(high - expected[driver]) < 1e-6, (driver, high)
        clipped = chart.evaluate(
            """svg => {
              const box = svg.getBoundingClientRect();
              return [...svg.querySelectorAll('text')].flatMap(label => {
                const ink = label.getBoundingClientRect();
                return ink.width > 0 &&
                  (ink.left < box.left - 2 || ink.right > box.right + 2)
                  ? [label.textContent] : [];
              });
            }"""
        )
        assert not clipped, (driver, clipped)
        domains[driver] = [low, high]
    _select_driver(page, "Gas price")
    return domains


def _touch_height(node: Locator) -> None:
    expect(node).to_be_visible()
    box = node.bounding_box()
    assert box is not None and box["height"] >= 40.0, (
        node.inner_text(),
        box,
    )


def _mobile(page: Page) -> None:
    page.set_viewport_size({"width": 375, "height": 812})
    _no_wide_page(page, 375)
    chart = page.locator('svg[role="img"][data-axis-min][data-axis-max]').first
    expect(chart).to_be_visible()
    labels = chart.locator(".axis-label").evaluate_all(
        """labels => labels.map(label => label.getBoundingClientRect().height)
          .filter(height => height > 0)"""
    )
    assert labels and min(labels) >= 11, labels
    _touch_height(_button(page, "Apply"))
    _touch_height(_button(page, "Inspect in Matrix"))
    gas = page.get_by_role("radio", name="Gas price", exact=True)
    _touch_height(gas.locator("xpath=.."))
    _touch_height(page.get_by_role("combobox", name="Delivery period", exact=True))
    undo = _button(page, "Undo last edit")
    _touch_height(undo)
    _no_wide_page(page, 375)


def _unshared_draft(page: Page, restored_value: str) -> None:
    browser = page.context.browser
    assert browser is not None
    stranger = browser.new_context(color_scheme="dark")
    try:
        copied = stranger.new_page()
        copied.goto(page.url, wait_until="domcontentloaded")
        expect(_metric(copied)).not_to_have_attribute("data-value", restored_value)
        expect(_metric(copied)).to_contain_text("86.79")
        assert _revision(copied) == 0
        expect(
            copied.get_by_text(
                re.compile(r"draft isn.t available in this browser", re.I)
            )
        ).to_be_visible()
    finally:
        stranger.close()


def _undo_restored_edit(page: Page, revision: int) -> None:
    undo = _button(page, "Undo last edit")
    expect(undo).to_be_enabled()
    undo.click()
    expect(_metric(page)).to_contain_text("96.18")
    _expect_revision(page, revision + 1)


def _decrease_pill(page: Page, url: str) -> None:
    other = page.context.new_page()
    try:
        _open_focus(other, url)
        _edit(other, "Gas price", "-20")
        expect(_metric(other)).to_contain_text("77.40")
        pill = other.locator(".studio-readout .hero .movement").first
        expect(pill).to_have_text(re.compile(r"[−-]£?9\.39"))
        _readable(pill)
    finally:
        other.close()


def _matrix_refresh(page: Page, revision: int) -> None:
    _button(page, "Inspect in Matrix").click()
    heading = page.get_by_role("heading", name="Technology × scenario matrix")
    expect(heading).to_be_visible()
    assert parse_qs(urlsplit(page.url).query)["view"] == ["matrix"]
    page.reload(wait_until="domcontentloaded")
    _readable(heading)
    assert _revision(page) == revision
    comparator = page.get_by_text(re.compile(r"^Comparison benchmark:")).first
    _readable(comparator)
    assert comparator.inner_text().count("Comparison benchmark:") == 1
    basis = page.get_by_text(re.compile(r"Flat nominal GBP per net MWh")).first
    _readable(basis)
    _select_view(page, "Focus")


def _desnz(page: Page) -> None:
    source_action = _button(page, "Load DESNZ sample data")
    expect(source_action).not_to_be_visible()
    _button(page, "Data & sources").click()
    source_action.click()
    confirmation = _button(page, "Replace workspace with DESNZ sample")
    expect(confirmation).to_be_visible()
    confirmation.click()
    expect(_text(page, "Data source: DESNZ sample data")).to_be_visible()
    quote = _metric(page)
    expect(quote).to_have_attribute("data-value", "£141.20/MWh")
    expect(page.locator(".quote-context").first).to_contain_text("Real 2024 GBP")
    _select_driver(page, "Gas price")
    _edit(page, "Gas price", "+10")
    _expect_revision(page, 1)
    expect(quote).not_to_have_attribute("data-value", "£141.20/MWh")
    _button(page, "Undo last edit").click()
    expect(quote).to_have_attribute("data-value", "£141.20/MWh")
    expect(_button(page, "Reload DESNZ sample data")).not_to_be_visible()
    expect(page.get_by_text("Monetary basis example", exact=True)).to_have_count(0)
    _readable(_text(page, "Model Inputs & Calculation Basis"))


def _sparse_matrix(page: Page) -> None:
    # The published dataset has gas cases at three load factors, but wind/solar
    # only at central. Test both selection orders, never coercing or blanking it.
    _select_view(page, "Matrix")
    missing = page.locator('[data-testid="stText"]').get_by_text(
        "Not modelled for this gas-load scenario", exact=True
    )
    scenario, technology = "studio_matrix_scenario", "studio_matrix_technology"
    high = "2030 high gas load"
    _choose_native(page, scenario, high)
    table = page.locator(".st-key-studio_matrix_default_table")
    gas_rank = table.get_by_role("row").filter(
        has=page.get_by_role("cell", name="Gas CCGT", exact=True)
    )
    # The Working column precedes Change. Assert its value and the single
    # match together while Streamlit removes the outgoing ranking.
    working = gas_rank.locator("td:nth-last-child(2)")
    expect(working).to_have_text(["103.03"])
    _choose_native(page, technology, "Onshore wind")
    expect(missing).to_be_visible()
    _button(page, "View central case").click()
    expect(missing).not_to_be_visible()
    _choose_native(page, technology, "Gas CCGT")
    _choose_native(page, technology, "Onshore wind")
    inspected = page.get_by_test_id("stMetricValue")
    expect(inspected).to_contain_text("59.93")
    last_valid_amount = inspected.inner_text()
    _choose_native(page, scenario, high)
    expect(missing).to_be_visible()
    expect(
        page.get_by_role("heading", name="Selected-scenario comparison")
    ).to_be_visible()
    _text(page, "SRMC").click()
    expect(
        page.get_by_text("SRMC uses the first six operating years", exact=False)
    ).to_be_visible()
    _text(page, "Annualised fixed cost").click()
    expect(page.get_by_text("Baseline (£/kW/year)", exact=True)).to_be_visible()
    _select_view(page, "Focus")
    expect(_metric(page)).to_have_attribute("data-value", last_valid_amount)


def _tablet_touch(page: Page, url: str) -> None:
    browser = page.context.browser
    assert browser
    if browser.browser_type.name != "chromium":
        return
    context = browser.new_context(
        viewport={"width": 768, "height": 850}, has_touch=True
    )
    try:
        tablet = context.new_page()
        _open_focus(tablet, url)
        assert tablet.evaluate('matchMedia("(pointer: coarse)").matches')
        box = _button(tablet, "Apply").bounding_box()
        assert box and box["height"] >= 44, box
        _no_wide_page(tablet, 768)
    finally:
        context.close()


def run(page: Page, url: str) -> dict[str, object]:
    """Verify a real reload, pinned attribution, chart axes and live layout."""
    _enter_dark(page, url)
    _case_options(page)
    expect(page.get_by_text("Monetary basis example", exact=True)).to_have_count(0)
    revision, restored_value = _input_and_restore(page)
    _unshared_draft(page, restored_value)
    delta = _attribution(page)
    domains = _axis_domains(page)
    _mobile(page)
    page.set_viewport_size({"width": 1440, "height": 900})
    _matrix_refresh(page, revision)
    _undo_restored_edit(page, revision)
    _decrease_pill(page, url)
    _desnz(page)
    _sparse_matrix(page)
    _tablet_touch(page, url)
    _return_to_classic(page)
    return {
        "refresh_revision": revision,
        "lcoe_delta_gbp_per_mwh": str(delta),
        "axis_domains": domains,
        "mobile_viewport_css_px": [375, 812],
        "minimum_tested_touch_target_css_px": 40,
        "desnz_load": True,
        "matrix_refresh": True,
        "matrix_sparse_selection_both_orders": True,
        "dark_classic_light_studio": True,
        "classic_rollback_and_reload": True,
    }


def main() -> None:
    """Run the polish acceptance journey with failure evidence."""
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--base-url", default="http://127.0.0.1:8502")
    args.add_argument("--browser", default="chromium", choices=["chromium", "webkit"])
    args.add_argument("--executable", default=None)
    args.add_argument("--out", default=Path("studio-qa-artifacts"), type=Path)
    options = args.parse_args()
    options.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as playwright:
        browser = getattr(playwright, options.browser).launch(
            executable_path=options.executable
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 900}, color_scheme="dark"
        )
        context.tracing.start(screenshots=True, snapshots=True, sources=True)
        page = context.new_page()
        try:
            result = run(page, options.base_url)
        except Exception:
            with suppress(Error):
                page.screenshot(path=options.out / "polish-failure.png", full_page=True)
            with suppress(Error):
                context.tracing.stop(path=options.out / "polish-trace.zip")
            raise
        else:
            context.tracing.stop()
            report = json.dumps(result, indent=2)
            (options.out / "polish.json").write_text(report + "\n", encoding="utf-8")
            print(report)
        finally:
            browser.close()


if __name__ == "__main__":
    main()

"""Verify real Chromium tab zoom in a temporary browser profile."""

import argparse
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from qa.studio_browser import _no_wide_page, _open_focus, _shift_field


def _extension(path: Path) -> None:
    path.mkdir()
    manifest = {
        "name": "Studio local zoom check",
        "version": "1.0",
        "manifest_version": 3,
        "permissions": ["tabs"],
        "background": {"service_worker": "background.js"},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (path / "background.js").write_text(
        "chrome.runtime.onInstalled.addListener(() => {});", encoding="utf-8"
    )


def main() -> None:
    """Test real browser zoom, not CSS zoom, page scale, or only a small viewport."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8502")
    parser.add_argument("--executable", help="Optional compatible Chromium binary")
    parser.add_argument("--out", default="studio-qa-artifacts", type=Path)
    args = parser.parse_args()
    location = urlsplit(args.base_url)
    if location.scheme != "http" or location.hostname not in {"127.0.0.1", "localhost"}:
        parser.error("The zoom check serves only the local Studio fixture.")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp, sync_playwright() as playwright:
        root = Path(temp)
        extension = root / "extension"
        _extension(extension)
        context = playwright.chromium.launch_persistent_context(
            str(root / "profile"),
            channel="chromium",
            executable_path=args.executable,
            no_viewport=True,
            ignore_default_args=["--disable-extensions"],
            args=[
                "--window-size=1280,900",
                f"--disable-extensions-except={extension}",
                f"--load-extension={extension}",
            ],
        )
        page = context.pages[0]
        try:
            _open_focus(page, args.base_url)
            initial = page.evaluate(
                "() => ({width: innerWidth, pixelRatio: devicePixelRatio})"
            )
            if not 1200 <= initial["width"] <= 1280:
                raise AssertionError(f"Unexpected desktop starting viewport: {initial}")
            worker = (
                context.service_workers[0]
                if context.service_workers
                else context.wait_for_event("serviceworker", timeout=10_000)
            )
            factor = worker.evaluate(
                """async (origin) => {
                    const tabs = await chrome.tabs.query({});
                    const tab = tabs.find(t => new URL(t.url).origin === origin);
                    await chrome.tabs.setZoom(tab.id, 4);
                    return await chrome.tabs.getZoom(tab.id);
                }""",
                f"{location.scheme}://{location.netloc}",
            )
            if not isclose(factor, 4):
                raise AssertionError(f"Expected 400% tab zoom, got {factor}.")
            page.wait_for_function(
                """({width, pixelRatio}) => Math.abs(innerWidth - width / 4) <= 1
                  && Math.abs(devicePixelRatio - 4 * pixelRatio) < 1e-6""",
                arg=initial,
                timeout=10_000,
            )
            css_width = page.evaluate("innerWidth")
            _no_wide_page(page, css_width)
            shift = _shift_field(page, "Gas price")
            shift.focus()
            expect(shift).to_be_in_viewport()
            visible = shift.evaluate(
                """el => {
                    const box = el.getBoundingClientRect();
                    return box.top >= 0 && box.bottom <= window.innerHeight;
                }"""
            )
            if not visible:
                raise AssertionError(
                    "The focused assumptions input is clipped at 400%."
                )
            page.screenshot(path=args.out / "zoom-400.png")
            (args.out / "zoom-400.json").write_text(
                json.dumps(
                    {
                        "tab_zoom": round(factor, 6),
                        "initial_viewport_width": initial["width"],
                        "css_viewport_width": css_width,
                    }
                ),
                encoding="utf-8",
            )
        except Exception:
            page.screenshot(path=args.out / "zoom-400-failure.png", full_page=True)
            raise
        finally:
            context.close()


if __name__ == "__main__":
    main()

"""Headless Chromium captures of Swagger UI, the six Streamlit tabs and every end-to-end flow.

The API and UI must already be running (run_e2e.sh starts them).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playwright.sync_api import Page, expect, sync_playwright

from src.utils.device import load_config, output_dir
from src.utils.logger import get_logger

WIDTH = 1500
TABS = [
    ("1 · Overview", "tab1_overview.png", "Parameter glossary"),
    ("2 · Demand Recovery", "tab2_demand_recovery.png", "days in view are censored"),
    ("3 · Shadow Price Simulator", "tab3_shadow_price.png", "Expected margin"),
    ("4 · Benchmarks", "tab4_benchmarks.png", "Stockout regimes"),
    ("5 · API Playground", "tab5_api_playground.png", "Parameter reference"),
    ("6 · End-to-End Flow", "tab6_end_to_end_flow.png", "Example decisions"),
]
FLOW_TAB = TABS[-1][0]


def settle(page: Page) -> None:
    page.wait_for_load_state("networkidle")
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=60_000)
    page.wait_for_timeout(2000)


def fit_to_content(page: Page) -> None:
    """Streamlit scrolls inside a container, so grow the viewport to the content height."""
    height = page.evaluate("""() => Math.max(...[...document.querySelectorAll(
        '[data-testid="stMain"], [data-testid="stAppViewContainer"], body')].map(e => e.scrollHeight))""")
    page.set_viewport_size({"width": WIDTH, "height": min(max(int(height) + 40, 900), 16000)})
    page.wait_for_timeout(1500)


def capture_tab(page: Page, url: str, label: str, marker: str, path: Path, logger) -> None:
    page.set_viewport_size({"width": WIDTH, "height": 900})
    page.goto(url, wait_until="networkidle")
    tab = page.get_by_role("tab", name=label)
    tab.wait_for(timeout=60_000)
    settle(page)
    tab.click()
    panel = page.get_by_role("tabpanel")
    expect(panel.get_by_text(marker).first).to_be_visible(timeout=60_000)
    fit_to_content(page)
    settle(page)
    if page.locator('[data-testid="stException"]').count():
        raise RuntimeError(f"{path.name}: the app raised an exception")
    page.screenshot(path=str(path))
    logger.info("captured %s", path.name)


def main() -> None:
    cfg = load_config()
    shots = output_dir(cfg, "screenshots")
    logger = get_logger("screenshots", output_dir(cfg, "logs") / "screenshots.log")
    api = f"http://127.0.0.1:{cfg['api']['port']}"
    ui = f"http://127.0.0.1:{cfg['ui']['port']}"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": 900})

        page.goto(f"{api}/apidocs/", wait_until="networkidle")
        expect(page.locator(".opblock")).to_have_count(4, timeout=30_000)
        page.wait_for_timeout(3000)  # MathJax typesetting
        page.screenshot(path=str(shots / "swagger_apidocs.png"), full_page=True)
        logger.info("captured swagger_apidocs.png")

        for label, filename, marker in TABS:
            capture_tab(page, ui, label, marker, shots / filename, logger)
        flows = json.loads((output_dir(cfg, "metrics") / "flow_examples.json").read_text(encoding="utf-8"))["flows"]
        for flow in flows:
            capture_tab(page, f"{ui}/?flow={flow['key']}", FLOW_TAB, "Stage 6: Ground-truth check",
                        shots / f"flow_{flow['key']}.png", logger)
        browser.close()


if __name__ == "__main__":
    main()

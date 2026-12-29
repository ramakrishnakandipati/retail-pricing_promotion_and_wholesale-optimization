"""End-to-end browser check of Swagger UI and the six workbench tabs (servers must be running)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
import requests  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402

from src.utils.config import load_config, out_dir  # noqa: E402

CFG = load_config()
API = os.environ.get("GRAPHCAR_API_URL", f"http://127.0.0.1:{CFG['serving']['api_port']}")
UI = os.environ.get("GRAPHCAR_UI_URL", f"http://127.0.0.1:{CFG['serving']['ui_port']}")
SHOTS = out_dir(CFG, "screenshots")
# tab label -> text that only appears once that tab has rendered
TABS = [("Overview", "Mathematical specification"), ("Graph Explorer", "Feature visualizations"),
        ("Elasticity Diagnostics", "Hyperparameter posteriors"), ("Cold-Start Simulator", "Inherited elasticity"),
        ("Price Optimizer", "Expected weekly profit"),
        ("End-to-End Flow", "Overall metrics by stage")]
FLOWS = [("Warm example 1", "warm_1"), ("Warm example 2", "warm_2"), ("Cold-start example 1", "cold_1"),
         ("Cold-start example 2", "cold_2")]


def _up(url: str) -> bool:
    try:
        return requests.get(url, timeout=5).ok
    except requests.RequestException:
        return False


@pytest.fixture(scope="module")
def page():
    if not (_up(f"{API}/health") and _up(UI)):
        pytest.fail(f"API ({API}) and UI ({UI}) must be running; use run_e2e.sh")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        view = browser.new_page(viewport={"width": 1600, "height": 1200})
        yield view
        browser.close()


def test_swagger(page):
    page.goto(f"{API}/apidocs/")
    expect(page.locator(".opblock").first).to_be_visible(timeout=60_000)
    assert page.locator(".opblock").count() == 5
    page.screenshot(path=str(SHOTS / "swagger_apidocs.png"), full_page=True)


@pytest.mark.parametrize("number,label,marker", [(i + 1, *t) for i, t in enumerate(TABS)])
def test_streamlit_tab(page, number, label, marker):
    page.set_viewport_size({"width": 1600, "height": 1200})
    page.goto(UI)
    tab = page.get_by_role("tab", name=label)
    tab.click(timeout=120_000)
    panel = page.locator('[role="tabpanel"]:visible').first
    expect(panel.get_by_text(marker).first).to_be_visible(timeout=180_000)
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=180_000)
    assert page.locator('[data-testid="stException"]').count() == 0, "the app raised an exception"
    # Streamlit scrolls an inner container, so grow the viewport to the content height
    page.wait_for_timeout(2500)
    _capture(page, panel, f"tab{number}_{label.lower().replace(' ', '_').replace('-', '_')}")


@pytest.mark.parametrize("label,slug", FLOWS)
def test_flow_example(page, label, slug):
    page.set_viewport_size({"width": 1600, "height": 1200})
    page.goto(UI)
    page.get_by_role("tab", name="End-to-End Flow").click(timeout=120_000)
    page.get_by_role("tab", name=label).click(timeout=180_000)
    inner = page.locator('[role="tabpanel"] [role="tabpanel"]:visible')
    expect(inner.get_by_text("Stage 6: Price optimisation")).to_be_visible(timeout=180_000)
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=180_000)
    assert page.locator('[data-testid="stException"]').count() == 0, "the app raised an exception"
    page.wait_for_timeout(2500)
    _capture(page, page.locator('[role="tabpanel"]:visible').first, f"flow_{slug}")


def _capture(page, panel, name: str):
    """Streamlit scrolls an inner container, so grow the viewport to the content height."""
    box = panel.first.bounding_box()
    page.set_viewport_size({"width": 1600, "height": max(900, min(int(box["y"] + box["height"]) + 40, 9000))})
    page.wait_for_timeout(2500)
    page.screenshot(path=str(SHOTS / f"{name}.png"))

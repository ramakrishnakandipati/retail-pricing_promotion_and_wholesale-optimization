"""Start the API and Streamlit, drive all six tabs and every example flow plus Swagger with Playwright, save screenshots."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from playwright.sync_api import expect, sync_playwright  # noqa: E402

from src.utils import load_config, out_dir, read_json  # noqa: E402

CFG = load_config()
API = f"http://127.0.0.1:{CFG['serving']['api_port']}"
UI = f"http://127.0.0.1:{CFG['serving']['ui_port']}"
SHOTS = out_dir(CFG, "screenshots")
# tab label, text that appears once rendered, file stem
TABS = [("Executive Overview", "Bottom 5 promotions", "tab1_executive_overview"),
        ("Dual-Graph Explorer", "Collinearity diagnostics", "tab2_dual_graph_explorer"),
        ("Promotion Simulator", "Most affected non-promoted SKUs", "tab3_promotion_simulator"),
        ("Calendar Optimizer", "Own volume lift vs net category margin", "tab4_calendar_optimizer"),
        ("Model Theory", "Parameter glossary", "tab5_model_theory"),
        ("End-to-End Flow", "Stage-by-stage flows", "tab6_end_to_end_flow")]


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for(url: str, process: subprocess.Popen, seconds: int = 180) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server for {url} exited with code {process.returncode}")
        try:
            urllib.request.urlopen(url, timeout=5)
            return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"{url} did not start")


def settle(page) -> None:
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=180_000)
    page.wait_for_timeout(2500)
    assert page.locator('[data-testid="stException"]').count() == 0, "the app raised an exception"


def capture_tab(page, label: str, marker: str, stem: str) -> None:
    page.set_viewport_size({"width": 1600, "height": 1200})
    page.goto(UI)
    page.get_by_role("tab", name=label).click(timeout=180_000)
    panel = page.locator('[role="tabpanel"]:visible').first
    expect(panel.get_by_text(marker).first).to_be_visible(timeout=180_000)
    settle(page)
    if label == "Promotion Simulator":  # interact: deepen the first discount and lengthen the campaign
        verdict = panel.locator('[data-testid="stAlert"]').first
        before = verdict.inner_text()
        sliders = panel.get_by_role("slider")
        for index, presses in ((0, 3), (sliders.count() - 1, 1)):
            sliders.nth(index).focus()
            for _ in range(presses):
                page.keyboard.press("ArrowRight")
            settle(page)
        assert verdict.inner_text() != before, "the simulator did not react to the sliders"
    fit_height(page, panel)
    page.screenshot(path=str(SHOTS / f"{stem}.png"))
    print(f"saved {stem}.png")


def fit_height(page, panel) -> None:
    """Streamlit scrolls an inner container, so grow the viewport to the content height."""
    box = panel.bounding_box()
    page.set_viewport_size({"width": 1600, "height": max(900, min(int(box["y"] + box["height"]) + 60, 12000))})
    page.wait_for_timeout(3000)


def capture_flow(page, label: str, slug: str) -> None:
    page.set_viewport_size({"width": 1600, "height": 1200})
    page.goto(UI)
    page.get_by_role("tab", name="End-to-End Flow").click(timeout=180_000)
    page.get_by_role("tab", name=label, exact=True).click(timeout=180_000)
    inner = page.locator('[role="tabpanel"] [role="tabpanel"]:visible').first
    expect(inner.get_by_text("Stage 6: Decision")).to_be_visible(timeout=180_000)
    settle(page)
    # shoot only this flow, not the overview tables above it
    page.set_viewport_size({"width": 1600, "height": 12000})
    page.wait_for_timeout(3000)
    inner.screenshot(path=str(SHOTS / f"flow_{slug}.png"))
    inner.locator('[data-testid="stPlotlyChart"]').first.screenshot(path=str(SHOTS / f"flow_{slug}_chart.png"))
    print(f"saved flow_{slug}.png")


def main() -> None:
    for port in (CFG["serving"]["api_port"], CFG["serving"]["ui_port"]):
        if port_busy(port):
            raise SystemExit(f"port {port} is already in use; stop that service or change configs/config.yaml")
    logs = out_dir(CFG, "logs")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    processes = []
    with open(logs / "api_server.log", "w") as api_log, open(logs / "ui_server.log", "w") as ui_log:
        try:
            processes.append(subprocess.Popen([sys.executable, str(ROOT / "api" / "app.py")], cwd=ROOT, env=env,
                                              stdout=api_log, stderr=subprocess.STDOUT))
            processes.append(subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "streamlit_app.py"),
                 "--server.headless", "true", "--server.address", "127.0.0.1", "--server.port",
                 str(CFG["serving"]["ui_port"]), "--browser.gatherUsageStats", "false"],
                cwd=ROOT, env=env, stdout=ui_log, stderr=subprocess.STDOUT))
            wait_for(f"{API}/health", processes[0])
            wait_for(UI, processes[1])
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={"width": 1600, "height": 1200})
                page.goto(f"{API}/apidocs/")
                expect(page.locator(".opblock").first).to_be_visible(timeout=60_000)
                assert page.locator(".opblock").count() == 5
                page.screenshot(path=str(SHOTS / "swagger_apidocs.png"), full_page=True)
                print("saved swagger_apidocs.png")
                for tab in TABS:
                    capture_tab(page, *tab)
                for flow in read_json(out_dir(CFG, "metrics") / "flow_examples.json")["flows"]:
                    capture_flow(page, flow["label"], flow["slug"])
                browser.close()
        finally:
            for process in processes:
                process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    main()

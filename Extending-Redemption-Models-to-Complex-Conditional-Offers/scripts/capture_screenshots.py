"""Screenshot the six Streamlit tabs, every example flow and Swagger. Uses running servers, or starts and stops its own."""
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
TABS = [("Executive Overview", "Holdout KPIs", "tab1_executive_overview"),
        ("Offer Decomposer", "Hurdle complexity H (top tier)", "tab2_offer_decomposer"),
        ("Bunching Simulator", "Bunching probability", "tab3_bunching_simulator"),
        ("Bundle Lab", "Inclusive values A / B", "tab4_bundle_lab"),
        ("Offer Optimizer", "Mathematical formulations and parameter glossary", "tab5_offer_optimizer"),
        ("End-to-End Flow", "Stage-by-stage flows", "tab6_end_to_end_flow")]


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for(url: str, process: subprocess.Popen | None = None, seconds: int = 180) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"server for {url} exited with code {process.returncode}")
        try:
            urllib.request.urlopen(url, timeout=5)
            return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"{url} did not start")


def settle(page) -> None:
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=180_000)
    page.wait_for_timeout(3000)
    assert page.locator('[data-testid="stException"]').count() == 0, "the app raised an exception"


def capture_tab(page, label: str, marker: str, stem: str) -> None:
    page.set_viewport_size({"width": 1600, "height": 1200})
    page.goto(UI)
    page.get_by_role("tab", name=label).click(timeout=180_000)
    panel = page.locator('[role="tabpanel"]:visible').first
    expect(panel.get_by_text(marker).first).to_be_visible(timeout=180_000)
    settle(page)
    # Streamlit scrolls an inner container, so grow the viewport to the content height
    box = panel.bounding_box()
    page.set_viewport_size({"width": 1600, "height": max(900, min(int(box["y"] + box["height"]) + 60, 12000))})
    page.wait_for_timeout(3000)
    page.screenshot(path=str(SHOTS / f"{stem}.png"))
    print(f"saved {stem}.png")


def capture_flow(page, label: str, slug: str) -> None:
    page.set_viewport_size({"width": 1600, "height": 1200})
    page.goto(UI)
    page.get_by_role("tab", name="End-to-End Flow").click(timeout=180_000)
    page.get_by_role("tab", name=label, exact=True).click(timeout=180_000)
    inner = page.locator('[role="tabpanel"] [role="tabpanel"]:visible').first
    expect(inner.get_by_text("Stage 6: Decision")).to_be_visible(timeout=180_000)
    settle(page)
    page.set_viewport_size({"width": 1600, "height": 12000})   # shoot this flow only, at full height
    page.wait_for_timeout(3000)
    inner.screenshot(path=str(SHOTS / f"flow_{slug}.png"))
    print(f"saved flow_{slug}.png")


def main() -> None:
    logs = out_dir(CFG, "logs")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    commands = {
        "api": (CFG["serving"]["api_port"], [sys.executable, "-m", "src.api.app"]),
        "ui": (CFG["serving"]["ui_port"], [sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py",
                                           "--server.port", str(CFG["serving"]["ui_port"]), "--server.headless",
                                           "true", "--browser.gatherUsageStats", "false"])}
    started = {}
    try:
        for name, (port, command) in commands.items():
            if not port_busy(port):
                with open(logs / f"{name}_server.log", "w") as handle:
                    started[name] = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                                     stderr=subprocess.STDOUT)
        wait_for(f"{API}/health", started.get("api"))
        wait_for(UI, started.get("ui"))
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            for tab in TABS:
                capture_tab(page, *tab)
            for flow in read_json(out_dir(CFG, "metrics") / "flow_examples.json")["flows"]:
                capture_flow(page, flow["label"], flow["slug"])
            page.set_viewport_size({"width": 1400, "height": 1000})
            page.goto(f"{API}/apidocs/")
            expect(page.get_by_text("/api/v1/optimize-offer").first).to_be_visible(timeout=60_000)
            page.screenshot(path=str(SHOTS / "swagger_apidocs.png"), full_page=True)
            print("saved swagger_apidocs.png")
            browser.close()
    finally:
        for process in started.values():
            process.terminate()
            process.wait(timeout=30)


if __name__ == "__main__":
    main()

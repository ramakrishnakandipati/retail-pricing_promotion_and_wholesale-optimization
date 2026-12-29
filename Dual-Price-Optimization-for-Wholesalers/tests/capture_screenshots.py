"""Screenshot the six Streamlit tabs, every end-to-end flow and Swagger. Uses running servers, or starts and stops its own."""
from __future__ import annotations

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

CFG = load_config()["serving"]
API = f"http://127.0.0.1:{CFG['api_port']}"
UI = f"http://127.0.0.1:{CFG['ui_port']}"
# tab label, text that appears once rendered, file stem
TABS = [("Executive Overview", "Policy detail", "tab1_executive_overview"),
        ("Stackelberg Simulator", "Optimal terms for", "tab2_stackelberg_simulator"),
        ("Account Diagnostics", "Forward-buying ratio", "tab3_account_diagnostics"),
        ("Trade Promotion Planner", "Download promotion plan", "tab4_trade_promotion_planner"),
        ("Math & Telemetry", "HTTP 200", "tab5_math_and_telemetry"),
        ("End-to-End Flow", "Stage 6: Decision and check", "tab6_end_to_end_flow")]


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for(url: str, process: subprocess.Popen | None, seconds: int = 240) -> None:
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


def capture_tab(page, label: str, marker: str, stem: str) -> None:
    page.set_viewport_size({"width": 1600, "height": 1200})
    page.goto(UI)
    page.get_by_role("tab", name=label).click(timeout=180_000)
    panel = page.locator('[role="tabpanel"]:visible').first
    expect(panel.get_by_text(marker).first).to_be_visible(timeout=240_000)
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=240_000)
    page.wait_for_timeout(3000)
    assert page.locator('[data-testid="stException"]').count() == 0, f"the app raised an exception on {label}"
    # Streamlit scrolls an inner container, so grow the viewport to the content height
    box = panel.bounding_box()
    page.set_viewport_size({"width": 1600, "height": max(900, min(int(box["y"] + box["height"]) + 60, 9000))})
    page.wait_for_timeout(3000)
    page.screenshot(path=str(out_dir("screenshots") / f"{stem}.png"))
    print(f"saved {stem}.png")


def capture_flow(page, label: str, slug: str) -> None:
    page.set_viewport_size({"width": 1600, "height": 1200})
    page.goto(UI)
    page.get_by_role("tab", name="End-to-End Flow").click(timeout=180_000)
    page.get_by_role("tab", name=label, exact=True).click(timeout=180_000)
    inner = page.locator('[role="tabpanel"] [role="tabpanel"]:visible').first
    expect(inner.get_by_text("Stage 6: Decision and check")).to_be_visible(timeout=240_000)
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=240_000)
    assert page.locator('[data-testid="stException"]').count() == 0, f"the app raised an exception on {label}"
    page.set_viewport_size({"width": 1600, "height": 9000})      # shoot this flow only, at full height
    page.wait_for_timeout(3000)
    inner.screenshot(path=str(out_dir("screenshots") / f"flow_{slug}.png"))
    print(f"saved flow_{slug}.png")


def main() -> None:
    logs = out_dir("logs")
    commands = {
        "api": (CFG["api_port"], [sys.executable, "-m", "src.api.app"]),
        "ui": (CFG["ui_port"], [sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py",
                                "--server.port", str(CFG["ui_port"]), "--server.headless", "true",
                                "--browser.gatherUsageStats", "false"])}
    started: dict[str, subprocess.Popen] = {}
    try:
        for name, (port, command) in commands.items():
            if port_busy(port):
                raise SystemExit(f"port {port} is already in use; stop that service or change config/config.yaml")
            with open(logs / f"{name}_server.log", "w") as handle:
                started[name] = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        wait_for(f"{API}/health", started["api"])
        wait_for(UI, started["ui"])
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader",
                                              "--ignore-gpu-blocklist"])   # WebGL for the 3-D surface
            page = browser.new_page()
            for tab in TABS:
                capture_tab(page, *tab)
            for flow in read_json(out_dir("metrics") / "flow_examples.json")["flows"]:
                capture_flow(page, flow["label"], flow["slug"])
            page.set_viewport_size({"width": 1400, "height": 1000})
            page.goto(f"{API}/apidocs/")
            expect(page.get_by_text("/api/v1/optimize/bilevel").first).to_be_visible(timeout=60_000)
            page.screenshot(path=str(out_dir("screenshots") / "swagger_apidocs.png"), full_page=True)
            print("saved swagger_apidocs.png")
            browser.close()
    finally:
        for process in started.values():
            process.terminate()
            process.wait(timeout=30)


if __name__ == "__main__":
    main()

"""Exercise the dashboard against an installed backend using headless Chromium."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True, help="Fresh environment's Python executable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    for port in (8000, 5173):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Smoke-test port {port} is already in use")
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       TRAINBISECT_RUNS_DIR=str(output / "runs"))
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    processes = []
    results = []
    with (output / "api.log").open("w") as api_log, (output / "frontend.log").open("w") as front_log:
        try:
            processes.append(subprocess.Popen([str(Path(args.python).resolve()), "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"], cwd=tempfile.gettempdir(), env=environment, stdout=api_log, stderr=subprocess.STDOUT, creationflags=flags))
            processes.append(subprocess.Popen(["node", "node_modules/vite/bin/vite.js", "--host", "127.0.0.1", "--port", "5173", "--strictPort"], cwd=root / "frontend", env=environment, stdout=front_log, stderr=subprocess.STDOUT, creationflags=flags))
            for url in ("http://127.0.0.1:8000/health", "http://127.0.0.1:5173"):
                deadline = time.monotonic() + 60
                while True:
                    try:
                        with urllib.request.urlopen(url, timeout=2) as response:
                            assert response.status == 200
                        break
                    except Exception:
                        if time.monotonic() > deadline:
                            raise
                        time.sleep(.25)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto("http://127.0.0.1:5173")
                page.get_by_text("Start a training run", exact=True).click()
                expect(page.get_by_label("Monitoring mode")).to_have_value("")
                expect(page.locator('select[name="detector"]')).to_have_value("v3")
                results.append({"case": "stable-default", "passed": True})
                for mode in ("", "lite", "balanced", "full"):
                    if not page.get_by_label("Monitoring mode").is_visible():
                        page.get_by_text("Start a training run", exact=True).click()
                    page.get_by_label("Monitoring mode").select_option(mode)
                    page.get_by_label("Injected fault").select_option("nan")
                    with page.expect_response(lambda response: response.url.endswith("/api/runs") and response.request.method == "POST") as started:
                        page.get_by_role("button", name="Start training", exact=True).click()
                    response = started.value
                    assert response.status == 202, response.text()
                    run_id = response.json()["run_id"]
                    expect(page.get_by_text("(11, 12]", exact=True)).to_be_visible(timeout=120000)
                    with urllib.request.urlopen(f"http://127.0.0.1:8000/api/runs/{run_id}/report") as report_response:
                        report = json.load(report_response)
                    assert report["localization_status"] == "verified", report
                    assert report["localization"]["first_failing_step"] == 12, report
                    results.append({"case": mode or "custom-v3", "run_id": run_id, "first_failing_step": 12, "passed": True})
                    page.screenshot(path=str(output / f"{mode or 'custom-v3'}.png"), full_page=True)
                assert not errors, errors
                browser.close()
            (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(json.dumps(results, indent=2))
        finally:
            for process in reversed(processes):
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    main()

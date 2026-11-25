"""Headless smoke test of the static web app: load, wait for the AI, play a few moves,
toggle the solver panel. Usage: python tests/web/smoke_web.py [--port 8765]"""

import argparse
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(a.port), "--directory", "web"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    errors = []
    try:
        with sync_playwright() as p:
            b = p.chromium.launch()
            page = b.new_page()
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://localhost:{a.port}/index.html")
            page.wait_for_function("document.querySelector('#backend').textContent.length > 0", timeout=60000)
            print("backend:", page.inner_text("#backend"))
            print("status:", page.inner_text("#status"))
            # human plays the centre column three times; the AI answers each time
            for i in range(3):
                page.click(f"#board rect.col-hit[data-col='3']")
                page.wait_for_function("document.querySelector('#status').textContent.includes('turn') || document.querySelector('#status').textContent.includes('win') || document.querySelector('#status').textContent.includes('Draw')", timeout=30000)
                discs = page.eval_on_selector_all("#board circle.disc:not(.ghost)", "els => els.length")
                print(f"after move {i + 1}: {discs} discs, status '{page.inner_text('#status')}', sims '{page.inner_text('#sim-count')}'")
            page.check("#show-solver")
            page.wait_for_function("document.querySelectorAll('#solver-cells div').length === 7", timeout=60000)
            print("solver cells:", page.inner_text("#solver-cells").replace("\n", " "))
            page.click("#lang-es" if page.query_selector("#lang-es") else "button[data-lang='es']")
            print("spanish status:", page.inner_text("#status"))
            page.screenshot(path="web/img/screenshot.png", full_page=True)
            b.close()
    finally:
        srv.terminate()
    if errors:
        print("console errors:", errors)
        sys.exit(1)
    print("web smoke test OK")


if __name__ == "__main__":
    main()

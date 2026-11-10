"""Optional browser smoke test; requires separately installed Playwright and Chrome."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page()
    page.goto("http://127.0.0.1:8000", wait_until="networkidle")
    page.locator("#file").set_input_files(str(Path(sys.argv[1]).resolve()))
    page.locator("#language").select_option(sys.argv[2])
    page.locator("#upload").click()
    page.wait_for_function("document.querySelector('#status').textContent.startsWith('识别完成')", timeout=120000)
    print("Recognized:", page.locator("#result").inner_text())
    print("Status:", page.locator("#status").inner_text())
    browser.close()

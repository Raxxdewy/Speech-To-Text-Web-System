"""Optional Playwright regression checks against a running local server.

Usage: python scripts/browser_upload_regression.py MP3_PATH [BASE_URL]
Requires Playwright and Chrome; the application itself does not.
"""

import io
import sys
import wave
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    mp3 = Path(sys.argv[1]).read_bytes()
    base_url = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 16000)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()
            page.goto(base_url, wait_until="networkidle")
            assert page.locator("#file").get_attribute("accept") is None
            # Simulate a previous successful recognition; errors below use the real backend.
            page.route("**/api/transcribe", lambda route: route.fulfill(json={
                "text": "previous result", "language": "zh", "duration_seconds": 1,
                "processing_seconds": 0.5,
            }))
            page.locator("#file").set_input_files({"name": "valid.wav", "mimeType": "audio/wav", "buffer": output.getvalue()})
            page.locator("#upload").click()
            expect(page.locator("#result")).to_have_text("previous result")
            expect(page.locator("#copy")).to_be_enabled()
            page.unroute_all(behavior="wait")

            for name, contents, mime, message in (
                ("renamed.wav", mp3, "audio/wav", "不支持此音频格式"),
                ("original.mp3", mp3, "audio/mpeg", "不支持此音频格式"),
                ("broken.wav", b"not an audio file", "audio/wav", "损坏或无法解码"),
            ):
                page.locator("#file").set_input_files({"name": name, "mimeType": mime, "buffer": contents})
                with page.expect_response(lambda response: response.url.endswith("/api/transcribe")) as response_info:
                    page.locator("#upload").click()
                assert response_info.value.status == 400
                expect(page.locator("#status")).to_contain_text(message)
                expect(page.locator("#record-state")).to_have_text("准备录音")
                expect(page.locator("#result")).to_have_text("识别完成后，文字会显示在这里")
                expect(page.locator("#copy")).to_be_disabled()
                for field in ("#result-language", "#duration", "#processing"):
                    expect(page.locator(field)).to_have_text("—")
                expect(page.locator("#upload")).to_be_enabled()
                print(f"PASS: {name}")
        finally:
            browser.close()


if __name__ == "__main__":
    main()

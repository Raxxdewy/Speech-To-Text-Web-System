"""Optional Chrome test: running server, existing local samples, no microphone."""

import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def main():
    mixed_path = Path(sys.argv[1])
    base_url = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
    english = ROOT / "asr_data_set/test_en/test_en_demo/12906384443438076827.wav"
    chinese = ROOT / "asr_data_set/test_zh/test_zh_demo/5079265307815312238.wav"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()
            page.goto(base_url, wait_until="networkidle")
            for path, wrong_mode, correct_mode, estimate in (
                (english, "zh", "en", "可能为英文"),
                (chinese, "en", "zh", "可能为中文"),
                (mixed_path, "en", "zh", "可能为中英混合"),
            ):
                page.locator("#language").select_option(wrong_mode)
                page.locator("#file").set_input_files(str(path))
                with page.expect_response(lambda r: r.url.endswith("/api/transcribe"), timeout=120000) as pending:
                    page.locator("#upload").click()
                assert pending.value.status == 422
                expect(page.locator("#precheck-message")).to_contain_text("未进行文字转换")
                expect(page.locator("#precheck-language")).to_have_text(estimate)
                expect(page.locator("#copy")).to_be_disabled()
                expect(page.locator("#result")).to_have_text("识别完成后，文字会显示在这里")
                expect(page.locator("#language")).to_have_value(wrong_mode)
                expect(page.locator("#record-state")).to_have_text("准备录音")
                page.locator("#language").select_option(correct_mode)
                with page.expect_response(lambda r: r.url.endswith("/api/transcribe"), timeout=120000) as pending:
                    page.locator("#retry").click()
                assert pending.value.status == 200
                assert pending.value.json()["language"] == correct_mode
                expect(page.locator("#copy")).to_be_enabled()
                expect(page.locator("#precheck-message")).to_be_hidden()
                expect(page.locator("#result-language")).to_have_text("English" if correct_mode == "en" else "中文普通话")
                expect(page.locator("#upload")).to_be_enabled()
                if path == mixed_path:
                    text = pending.value.json()["text"]
                    assert "carriage" in text.lower()
                    assert any("\u4e00" <= c <= "\u9fff" for c in text)
                print(f"PASS real audio: reject {path.name} in {wrong_mode}, retry same audio in {correct_mode}")

            # Simulate a recorded Blob, without opening any microphone device.
            page.evaluate("""async () => {
              const audio = document.querySelector('#file').files[0];
              window.simulatedRecording = new File([await audio.arrayBuffer()], 'recording.webm', {type: 'audio/webm'});
            }""")
            page.locator("#language").select_option("en")
            page.route("**/api/transcribe", lambda route: route.fulfill(status=422, json={
                "code": "language_uncertain", "detail": "无法确认语言，本次未进行文字转换。",
                "detected_language": "uncertain", "language": "en", "suggested_language": None,
            }))
            page.evaluate("submit(window.simulatedRecording)")
            expect(page.locator("#precheck-message")).to_contain_text("无法确认语言")
            expect(page.locator("#precheck-language")).to_have_text("无法确定")
            expect(page.locator("#copy")).to_be_disabled()
            expect(page.locator("#retry")).to_be_visible()
            print("PASS simulated recording Blob: uncertainty blocks and retains audio for retry")
        finally:
            browser.close()


if __name__ == "__main__":
    main()

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import asr
from app.main import app


@pytest.fixture
def wav_bytes():
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 16000)
    return output.getvalue()


@pytest.mark.parametrize("detected,selected,code,suggested", [
    ("en", "zh", "language_mismatch", "en"),
    ("zh", "en", "language_mismatch", "zh"),
    ("mixed", "en", "language_mismatch", "zh"),
    ("uncertain", "zh", "language_uncertain", None),
    ("uncertain", "en", "language_uncertain", None),
    ("no_speech", "zh", "no_speech", None),
    ("unsupported", "zh", "language_unsupported", None),
])
def test_rejection_never_calls_transcription(monkeypatch, wav_bytes, detected, selected, code, suggested):
    monkeypatch.setattr(asr, "precheck_language", lambda _: detected)
    def forbidden(*args):
        pytest.fail("Rejected audio must never enter transcription")
    monkeypatch.setattr(asr, "transcribe", forbidden)
    response = TestClient(app).post("/api/transcribe", files={"file": ("test.wav", wav_bytes)}, data={"language": selected})
    assert response.status_code == 422
    result = response.json()
    assert result["code"] == code
    assert result["language"] == selected
    assert result["detected_language"] == detected
    assert result["suggested_language"] == suggested
    assert "未进行文字转换" in result["detail"]
    assert "text" not in result


@pytest.mark.parametrize("detected,selected", [("zh", "zh"), ("en", "en"), ("mixed", "zh")])
def test_matching_mode_transcribes_once(monkeypatch, wav_bytes, detected, selected):
    order = []
    def precheck(_):
        order.append("precheck")
        return detected
    def transcribe(_, language, *, preserve_english=False):
        assert preserve_english == (detected == "mixed")
        order.append(language)
        return "中文 English"
    monkeypatch.setattr(asr, "precheck_language", precheck)
    monkeypatch.setattr(asr, "transcribe", transcribe)
    response = TestClient(app).post("/api/transcribe", files={"file": ("test.wav", wav_bytes)}, data={"language": selected})
    assert response.status_code == 200
    assert response.json()["language"] == selected
    assert response.json()["detected_language"] == detected
    assert order == ["precheck", selected]


def test_precheck_failure_does_not_fall_through(monkeypatch, wav_bytes):
    def fail(_):
        raise RuntimeError("failed")
    monkeypatch.setattr(asr, "precheck_language", fail)
    monkeypatch.setattr(asr, "transcribe", lambda *_: pytest.fail("Must not transcribe"))
    response = TestClient(app).post("/api/transcribe", files={"file": ("test.wav", wav_bytes)}, data={"language": "zh"})
    assert response.status_code == 503
    assert "预检失败" in response.json()["detail"]


@pytest.mark.parametrize("detections,expected", [
    ([("zh", 0.95)], "zh"),
    ([("en", 0.95)], "en"),
    ([("en", 0.6)], "uncertain"),
    ([("zh", 0.95), ("en", 0.95)], "mixed"),
    ([("zh", 0.95), ("fr", 0.95)], "unsupported"),
])
def test_voiced_window_detection(monkeypatch, detections, expected):
    length = 6 * 16000 if len(detections) == 1 else 9 * 16000
    calls = []
    results = iter(detections)
    class Model:
        def detect_language(self, **kwargs):
            assert set(kwargs) == {"audio"}
            calls.append(len(kwargs["audio"]))
            language, probability = next(results)
            return language, probability, []
    monkeypatch.setattr(asr, "_model", Model())
    monkeypatch.setattr(asr, "get_speech_timestamps", lambda _: [{"start": 0, "end": length}])
    assert asr.precheck_language(np.zeros(length, dtype=np.float32)) == expected
    assert len(calls) == len(detections)


@pytest.mark.parametrize("speech,expected", [([], "no_speech"), ([{"start": 0, "end": 16000}], "uncertain")])
def test_no_voice_and_short_voice_do_not_load_model(monkeypatch, speech, expected):
    monkeypatch.setattr(asr, "get_speech_timestamps", lambda _: speech)
    monkeypatch.setattr(asr, "_load_model", lambda: pytest.fail("Should not load model"))
    assert asr.precheck_language(np.zeros(64000, dtype=np.float32)) == expected


def test_mixed_prompt_preserves_task_and_does_not_rewrite_output(monkeypatch):
    class Segment:
        text = "中文 OpenCode"
    class Model:
        def transcribe(self, samples, **options):
            assert options == {"language": "zh", "task": "transcribe", "initial_prompt": asr.CHINESE_TRANSCRIPTION_PROMPT, "vad_filter": True}
            return iter([Segment()]), None
    monkeypatch.setattr(asr, "_model", Model())
    assert asr.transcribe(np.zeros(100, dtype=np.float32), "zh", preserve_english=True) == "中文 OpenCode"


def test_plain_chinese_keeps_original_decoding_options(monkeypatch):
    class Model:
        def transcribe(self, samples, **options):
            assert options == {"language": "zh", "task": "transcribe"}
            return iter([]), None
    monkeypatch.setattr(asr, "_model", Model())
    assert asr.transcribe(np.zeros(100, dtype=np.float32), "zh") == ""

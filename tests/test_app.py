import io
import math
import struct
import wave

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import asr
from app.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(asr, "precheck_language", lambda _: "zh")
    return TestClient(app)


@pytest.fixture
def wav_bytes():
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"".join(struct.pack("<h", int(1000 * math.sin(i / 10))) for i in range(16000)))
    return output.getvalue()


def test_health_and_page(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert "Start Recording" in client.get("/").text


@pytest.mark.parametrize("language", ["zh", "en"])
def test_transcribe_wav(client, wav_bytes, monkeypatch, language):
    seen = []
    monkeypatch.setattr(asr, "precheck_language", lambda _: language)
    monkeypatch.setattr(asr, "transcribe", lambda samples, lang: seen.append((len(samples), lang)) or "hello")
    response = client.post("/api/transcribe", files={"file": ("test.wav", wav_bytes, "audio/wav")}, data={"language": language})
    assert response.status_code == 200
    assert response.json()["text"] == "hello"
    assert response.json()["duration_seconds"] == 1
    assert response.json()["language"] == language
    assert response.json()["processing_seconds"] >= 0
    assert seen == [(16000, language)]


@pytest.mark.parametrize("content", [b"", b"broken audio"])
def test_bad_audio(client, content):
    response = client.post("/api/transcribe", files={"file": ("test.wav", content, "audio/wav")}, data={"language": "zh"})
    assert response.status_code == 400


def test_invalid_language(client, wav_bytes):
    response = client.post("/api/transcribe", files={"file": ("test.wav", wav_bytes)}, data={"language": "fr"})
    assert response.status_code == 422


def test_size_limit(client):
    response = client.post("/api/transcribe", files={"file": ("huge.wav", b"a" * (10 * 1024 * 1024 + 1))}, data={"language": "zh"})
    assert response.status_code == 413


def test_model_failure(client, wav_bytes, monkeypatch):
    monkeypatch.setattr(asr, "precheck_language", lambda _: "en")
    def fail(*args):
        raise RuntimeError("failure")
    monkeypatch.setattr(asr, "transcribe", fail)
    response = client.post("/api/transcribe", files={"file": ("test.wav", wav_bytes)}, data={"language": "en"})
    assert response.status_code == 503
    assert "模型" in response.json()["detail"]


def test_empty_result(client, wav_bytes, monkeypatch):
    monkeypatch.setattr(asr, "precheck_language", lambda _: "en")
    monkeypatch.setattr(asr, "transcribe", lambda *_: "")
    response = client.post("/api/transcribe", files={"file": ("test.wav", wav_bytes)}, data={"language": "en"})
    assert response.status_code == 200
    assert response.json()["text"] == ""


def test_webm_opus_upload(client, monkeypatch):
    output = io.BytesIO()
    with av.open(output, "w", format="webm") as container:
        stream = container.add_stream("libopus", rate=48000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 48000), dtype=np.int16), format="s16", layout="mono")
        frame.sample_rate = 48000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    monkeypatch.setattr(asr, "transcribe", lambda *_: "")
    response = client.post("/api/transcribe", files={"file": ("recording.webm", output.getvalue(), "audio/webm")}, data={"language": "zh"})
    assert response.status_code == 200
    assert response.json()["duration_seconds"] == pytest.approx(1, abs=0.05)


def test_reject_other_audio_format(client):
    output = io.BytesIO()
    with av.open(output, "w", format="flac") as container:
        stream = container.add_stream("flac", rate=16000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 16000), dtype=np.int16), format="s16", layout="mono")
        frame.sample_rate = 16000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    response = client.post("/api/transcribe", files={"file": ("audio.flac", output.getvalue())}, data={"language": "en"})
    assert response.status_code == 400


def test_mp3_renamed_to_wav_is_rejected_by_actual_format(client):
    output = io.BytesIO()
    with av.open(output, "w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=16000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 16000), dtype=np.int16), format="s16", layout="mono")
        frame.sample_rate = 16000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    response = client.post("/api/transcribe", files={"file": ("renamed.wav", output.getvalue(), "audio/wav")}, data={"language": "zh"})
    assert response.status_code == 400
    assert "不支持" in response.json()["detail"]


def test_asr_passes_language_and_consumes_segments(monkeypatch):
    calls = []
    class Segment:
        text = " hello"
    class Model:
        def transcribe(self, samples, **kwargs):
            calls.append(kwargs)
            return iter([Segment(), Segment()]), None
    monkeypatch.setattr(asr, "_model", Model())
    assert asr.transcribe(np.zeros(100, dtype=np.float32), "en") == "hello hello"
    assert calls == [{"language": "en", "task": "transcribe"}]


@pytest.mark.parametrize(("language", "expected"), [("zh", "欢迎使用语音识别系统"), ("en", "歡迎使用語音識別系統")])
def test_only_chinese_results_are_converted(client, wav_bytes, monkeypatch, language, expected):
    monkeypatch.setattr(asr, "precheck_language", lambda _: language)
    monkeypatch.setattr(asr, "transcribe", lambda *_: "歡迎使用語音識別系統")
    response = client.post("/api/transcribe", files={"file": ("test.wav", wav_bytes)}, data={"language": language})
    assert response.status_code == 200
    assert response.json()["text"] == expected

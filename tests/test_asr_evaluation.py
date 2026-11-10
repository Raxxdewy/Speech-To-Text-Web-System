import csv
import io
import struct
import wave

import httpx
import pytest

from tests import asr_test


@pytest.fixture
def audio_path(tmp_path):
    path = tmp_path / "测试.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 16000)
    return path


def test_zh_prediction_converted_before_cer_but_english_unchanged():
    assert asr_test.edit_counts("中共闽宁镇，纪律检查委员会。", "中共閩寧鎮紀律檢查委員會", "zh") == (0, 12)
    assert asr_test.normalize("A，  B!", "en") == "a b"


def test_chinese_latin_case_only_and_no_number_conversion():
    assert asr_test.edit_counts("使用 OpenCode 开发", "使用 opencode 開發", "zh")[0] == 0
    assert asr_test.edit_counts("有二十个人", "有20个人", "zh")[0] > 0


def test_mixed_metrics_word_boundaries_and_absent_reference():
    assert asr_test.mixed_counts("使用 OpenCode 开发", "使用 OPEN code 開發") == ((0, 4), (2, 1))
    assert asr_test.mixed_counts("纯中文", "纯中文 english") is None
    assert asr_test.mixed_counts("English only", "English only") is None
    assert asr_test.mixed_counts("中文 café", "中文 CAFÉ") == ((0, 2), (0, 1))


def test_mixed_rows_and_micro_averaging(audio_path):
    def handler(_):
        return httpx.Response(200, json={"text": "使用 OPEN code 開發"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = asr_test.evaluate_one(client, "http://test", 60, "zh", audio_path, "使用 OpenCode 开发")
    assert record[0]["prediction"] == "使用 OPEN code 開發"
    assert record[0]["mixed_zh_cer_percent"] == 0
    assert record[0]["mixed_en_wer_percent"] == 200
    failed = (dict(record[0], reference="你好 world", prediction="", status="timeout"), True, 2, 2)
    summary = asr_test.summarize("zh", [record, failed])
    assert summary["mixed_reference_count"] == 2
    assert summary["mixed_success_count"] == 1
    assert summary["mixed_zh_cer_all_percent"] == pytest.approx(100 * 2 / 6, abs=0.001)
    assert summary["mixed_en_wer_all_percent"] == 150
    assert summary["mixed_en_wer_success_percent"] == 200
    assert summary["scoring_policy"] == asr_test.SCORING_POLICY


def test_result_files_include_policy_and_mixed_columns(tmp_path, audio_path, monkeypatch):
    import sys

    monkeypatch.setattr(asr_test, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(asr_test, "load_samples", lambda *_: [(audio_path, "中文 Hello")])
    original_client = httpx.Client
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"text": "中文 HELLO"}))
    monkeypatch.setattr(asr_test.httpx, "Client", lambda **_: original_client(transport=transport))
    monkeypatch.setattr(sys, "argv", ["asr_test.py", "--count", "1"])
    asr_test.main()
    directory = tmp_path / "results" / "1.0.1"
    with (directory / "test_details.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["prediction"] == "中文 HELLO"
    assert rows[0]["mixed_zh_cer_percent"] == "0.0"
    assert rows[0]["mixed_en_wer_percent"] == "0.0"
    assert rows[1]["mixed_en_wer_percent"] == ""
    with (directory / "test_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        summaries = list(csv.DictReader(handle))
    assert summaries[0]["scoring_policy"] == asr_test.SCORING_POLICY
    assert summaries[0]["mixed_reference_count"] == "1"


def test_weighted_counts_and_statuses(audio_path):
    def handler(request):
        assert b'name="language"' in request.content
        return httpx.Response(200, json={"text": "閩寧"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = asr_test.evaluate_one(client, "http://test/api/transcribe", 60, "zh", audio_path, "闽宁")
    assert record[0]["prediction"] == "閩寧"
    assert record[0]["error_rate"] == 0
    assert record[0]["status"] == "success"
    assert record[1] is True
    failure = (dict(record[0], status="error", prediction=""), True, 4, 4)
    summary = asr_test.summarize("zh", [record, failure])
    assert summary["error_rate_all_percent"] == pytest.approx(100 * 4 / 6, abs=0.001)
    assert summary["error_rate_success_percent"] == 0
    assert summary["success_rate_percent"] == 50


@pytest.mark.parametrize("kind,status", [("timeout", "timeout"), ("empty", "empty"), ("http", "error")])
def test_failure_treated_as_empty(audio_path, kind, status):
    def handler(request):
        if kind == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if kind == "http":
            return httpx.Response(500, json={"detail": "failed"})
        return httpx.Response(200, json={"text": ""})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        row, attempted, errors, words = asr_test.evaluate_one(client, "http://test/api/transcribe", 1, "en", audio_path, "hello world")
    assert attempted and row["status"] == status
    assert (errors, words, row["error_rate"]) == (2, 2, 100)


def test_fixed_seed_and_tsv_matching(tmp_path, audio_path):
    for i in range(5):
        (tmp_path / f"{i}.wav").write_bytes(audio_path.read_bytes())
    audio_path.unlink()
    tsv = tmp_path / "refs.tsv"
    with tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        for i in range(5):
            writer.writerow([i, f"{i}.wav", "raw", "标准答案"])
    assert asr_test.load_samples(tmp_path, tsv, 3, 42) == asr_test.load_samples(tmp_path, tsv, 3, 42)
    assert len(asr_test.load_samples(tmp_path, tsv, None, 42)) == 5


@pytest.mark.parametrize("language,reference,prediction", [
    ("zh", '“你好，世界。', "你好世界"),
    ("en", '"Hello, world.', "hello world"),
])
def test_unmatched_quotes_do_not_merge_tsv_fields(tmp_path, audio_path, language, reference, prediction):
    tsv = tmp_path / "refs.tsv"
    tsv.write_text(f'1\t{audio_path.name}\traw\t{reference}\t" h | e | l | l | o |\t16000\n', encoding="utf-8")
    samples = asr_test.load_samples(tmp_path, tsv, 1, 42)
    assert samples == [(audio_path, reference)]
    errors, _ = asr_test.edit_counts(samples[0][1], prediction, language)
    assert errors == 0


def test_p95_nearest_rank():
    records = [(dict(language="en", status="success", response_s=i, duration_s=1), True, 0, 1) for i in range(1, 21)]
    summary = asr_test.summarize("en", records)
    assert summary["p95_response_s"] == 19
    assert summary["overall_rtf"] == 10.5


def test_float_pcm_wav_duration(tmp_path):
    samples = b"\x00\x00\x00\x00" * 16000
    fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
    data = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(samples)) + samples
    path = tmp_path / "float.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(data)) + data)
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"text": "hello"}))) as client:
        row, attempted, _, _ = asr_test.evaluate_one(client, "http://test", 60, "en", path, "hello")
    assert attempted and row["status"] == "success"
    assert row["duration_s"] == 1


def test_create_next_run_dir_never_overwrites(tmp_path):
    (tmp_path / "1.0.1").mkdir()
    (tmp_path / "1.0.3").mkdir()
    (tmp_path / "1.0.3" / "keep.txt").write_text("keep", encoding="utf-8")
    (tmp_path / "other").mkdir()
    assert asr_test.create_next_run_dir(tmp_path).name == "1.0.4"
    assert asr_test.create_next_run_dir(tmp_path).name == "1.0.5"
    assert (tmp_path / "1.0.3" / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_first_run_starts_at_101(tmp_path):
    assert asr_test.create_next_run_dir(tmp_path / "results").name == "1.0.1"

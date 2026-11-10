"""Sequential, reproducible evaluation of the running HTTP ASR service."""

import argparse
import csv
import math
import random
import re
import time
import unicodedata
from io import BytesIO
from pathlib import Path

import av
import httpx
import jiwer
from faster_whisper.audio import decode_audio
from opencc import OpenCC

ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = ROOT / "tests" / "results"
CONVERTER = OpenCC("t2s")
DETAIL_FIELDS = ["language", "file_name", "duration_s", "reference", "prediction", "response_s", "rtf", "error_rate", "status", "error_message", "mixed_zh_cer_percent", "mixed_en_wer_percent"]
SUMMARY_FIELDS = ["language", "test_files", "requests_sent", "successes", "success_rate_percent", "error_rate_all_percent", "error_rate_success_percent", "mean_response_s", "p95_response_s", "overall_rtf", "timeouts", "failures", "empty_results", "scoring_policy", "mixed_reference_count", "mixed_success_count", "mixed_zh_cer_all_percent", "mixed_zh_cer_success_percent", "mixed_en_wer_all_percent", "mixed_en_wer_success_percent"]
SCORING_POLICY = "v2-zh-latin-lowercase-mixed-no-number-conversion"


def normalize(text, language, prediction=False):
    if language == "zh" and prediction:
        text = CONVERTER.convert(text)
    text = text.lower()
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("P"))
    return "".join(text.split()) if language == "zh" else " ".join(text.split())


def edit_counts(reference, prediction, language):
    ref = normalize(reference, language)
    hyp = normalize(prediction, language, prediction=True)
    if not ref:
        raise ValueError("归一化后参考文本为空")
    result = jiwer.process_characters(ref, hyp) if language == "zh" else jiwer.process_words(ref, hyp)
    return result.substitutions + result.deletions + result.insertions, result.hits + result.substitutions + result.deletions


def mixed_components(text, prediction=False):
    """Extract CJK characters and Latin words without changing the raw text."""
    if prediction:
        text = CONVERTER.convert(text)
    text = normalize(text, "en")  # Preserve spaces between Latin words.
    chinese = "".join(ch for ch in text if unicodedata.name(ch, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")))
    latin = "".join(ch if ch.isalpha() and "LATIN" in unicodedata.name(ch, "") else " " for ch in text)
    return chinese, " ".join(latin.split())


def mixed_counts(reference, prediction):
    ref_zh, ref_en = mixed_components(reference)
    if not ref_zh or not ref_en:
        return None
    hyp_zh, hyp_en = mixed_components(prediction, prediction=True)
    zh_result = jiwer.process_characters(ref_zh, hyp_zh)
    en_result = jiwer.process_words(ref_en, hyp_en)
    def counts(result):
        return (result.substitutions + result.deletions + result.insertions,
                result.hits + result.substitutions + result.deletions)
    return counts(zh_result), counts(en_result)


def load_samples(audio_dir, tsv_path, count, seed):
    refs = {}
    with tsv_path.open(encoding="utf-8-sig", newline="") as handle:
        # FLEURS TSV fields can contain unmatched literal quotation marks.
        for number, row in enumerate(csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE), 1):
            if len(row) < 4:
                raise ValueError(f"TSV 第 {number} 行列数不足: {tsv_path}")
            if row[1] in refs:
                raise ValueError(f"TSV 文件名重复: {row[1]}")
            refs[row[1]] = row[3]
    files = sorted((p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"), key=lambda p: p.name)
    if not files:
        raise ValueError(f"没有找到 WAV: {audio_dir}")
    missing = [p.name for p in files if p.name not in refs or not refs[p.name].strip()]
    if missing:
        raise ValueError(f"有 {len(missing)} 个 WAV 缺少参考文本: {missing[:5]}")
    if count is not None and count > len(files):
        raise ValueError(f"{audio_dir} 仅有 {len(files)} 条，少于请求数量 {count}")
    selected = random.Random(seed).sample(files, count if count is not None else len(files))
    return [(p, refs[p.name]) for p in selected]


def evaluate_one(client, url, timeout, language, path, reference):
    row = dict.fromkeys(DETAIL_FIELDS, "")
    row.update(language=language, file_name=path.name, reference=reference, status="error")
    attempted = False
    try:
        data = path.read_bytes()
        duration = len(decode_audio(BytesIO(data), sampling_rate=16000)) / 16000
        if duration <= 0:
            raise ValueError("音频时长无效")
        row["duration_s"] = round(duration, 6)
        started = time.monotonic()
        try:
            attempted = True
            response = client.post(url, data={"language": language}, files={"file": (path.name, data, "audio/wav")}, timeout=timeout)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict) or not isinstance(body.get("text"), str):
                raise ValueError("响应 JSON 缺少字符串 text")
        finally:
            row["response_s"] = round(time.monotonic() - started, 6)
        row["prediction"] = body["text"]
        if not body["text"].strip():
            row.update(status="empty", error_message="接口返回空文本")
        else:
            row.update(status="success", rtf=round(row["response_s"] / duration, 6))
    except httpx.TimeoutException as exc:
        row.update(status="timeout", error_message=str(exc) or "请求超时")
    except (av.error.FFmpegError, httpx.HTTPError, OSError, EOFError, ValueError) as exc:
        row.update(status="error", error_message=f"{type(exc).__name__}: {exc}")
    errors, words = edit_counts(reference, row["prediction"] if row["status"] == "success" else "", language)
    row["error_rate"] = round(100 * errors / words, 4)
    mixed = mixed_counts(reference, row["prediction"] if row["status"] == "success" else "") if language == "zh" else None
    if mixed:
        (zh_errors, zh_total), (en_errors, en_total) = mixed
        row["mixed_zh_cer_percent"] = round(100 * zh_errors / zh_total, 4)
        row["mixed_en_wer_percent"] = round(100 * en_errors / en_total, 4)
    return row, attempted, errors, words


def summarize(language, records):
    all_records = [r for r in records if r[0]["language"] == language]
    successful = [r for r in all_records if r[0]["status"] == "success"]
    attempts = sum(r[1] for r in all_records)
    def rate(items):
        denominator = sum(r[3] for r in items)
        return round(100 * sum(r[2] for r in items) / denominator, 4) if denominator else ""
    times = sorted(r[0]["response_s"] for r in successful)
    audio_seconds = sum(r[0]["duration_s"] for r in successful)
    mixed = [(r, mixed_counts(r[0].get("reference", ""), r[0].get("prediction", "") if r[0]["status"] == "success" else ""))
             for r in all_records] if language == "zh" else []
    mixed = [(r, counts) for r, counts in mixed if counts is not None]
    def mixed_rate(items, index):
        denominator = sum(counts[index][1] for _, counts in items)
        return round(100 * sum(counts[index][0] for _, counts in items) / denominator, 4) if denominator else ""
    mixed_success = [(r, counts) for r, counts in mixed if r[0]["status"] == "success"]
    return dict(language=language, test_files=len(all_records), requests_sent=attempts, successes=len(successful),
                success_rate_percent=round(100 * len(successful) / attempts, 4) if attempts else "",
                error_rate_all_percent=rate(all_records), error_rate_success_percent=rate(successful),
                mean_response_s=round(sum(times) / len(times), 6) if times else "",
                p95_response_s=times[math.ceil(0.95 * len(times)) - 1] if times else "",
                overall_rtf=round(sum(times) / audio_seconds, 6) if audio_seconds else "",
                timeouts=sum(r[0]["status"] == "timeout" for r in all_records),
                failures=sum(r[0]["status"] == "error" for r in all_records),
                empty_results=sum(r[0]["status"] == "empty" for r in all_records), scoring_policy=SCORING_POLICY,
                mixed_reference_count=len(mixed), mixed_success_count=len(mixed_success),
                mixed_zh_cer_all_percent=mixed_rate(mixed, 0), mixed_zh_cer_success_percent=mixed_rate(mixed_success, 0),
                mixed_en_wer_all_percent=mixed_rate(mixed, 1), mixed_en_wer_success_percent=mixed_rate(mixed_success, 1))


def create_next_run_dir(results_root):
    """Reserve the next 1.0.x directory without overwriting any existing run."""
    results_root.mkdir(parents=True, exist_ok=True)
    versions = [int(match.group(1)) for path in results_root.iterdir()
                if (match := re.fullmatch(r"1\.0\.(\d+)", path.name))]
    version = max(versions, default=0) + 1
    while True:
        output_dir = results_root / f"1.0.{version}"
        try:
            output_dir.mkdir()
            return output_dir
        except FileExistsError:
            version += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zh-audio", type=Path, default=ROOT / "asr_data_set/test_zh/test_zh_demo")
    parser.add_argument("--zh-tsv", type=Path, default=ROOT / "asr_data_set/test_zh/test_zh.tsv")
    parser.add_argument("--en-audio", type=Path, default=ROOT / "asr_data_set/test_en/test_en_demo")
    parser.add_argument("--en-tsv", type=Path, default=ROOT / "asr_data_set/test_en/test_en.tsv")
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/transcribe")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--count", default="100", help="每种语言数量，或 all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None, help="自定义输出目录；默认自动创建 tests/results/1.0.x")
    args = parser.parse_args()
    try:
        count = None if args.count.lower() == "all" else int(args.count)
        if (count is not None and count < 1) or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("数量和超时必须为正数")
        datasets = {lang: load_samples(audio, tsv, count, args.seed) for lang, audio, tsv in
                    [("zh", args.zh_audio, args.zh_tsv), ("en", args.en_audio, args.en_tsv)]}
        for lang, items in datasets.items():
            for _, ref in items:
                if not normalize(ref, lang):
                    raise ValueError(f"{lang} 参考文本归一化后为空")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output_dir = args.output_dir if args.output_dir is not None else create_next_run_dir(RESULTS_ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path, summary_path = (output_dir / "test_details.csv", output_dir / "test_summary.csv")
    if detail_path.exists() or summary_path.exists():
        parser.error("输出文件已存在；请使用新的 --output-dir，避免覆盖已有结果")
    records = []
    with detail_path.open("x", encoding="utf-8-sig", newline="") as detail, httpx.Client(trust_env=False) as client:
        writer = csv.DictWriter(detail, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        detail.flush()
        try:
            for lang, samples in datasets.items():
                for index, (path, reference) in enumerate(samples, 1):
                    record = evaluate_one(client, args.url, args.timeout, lang, path, reference)
                    records.append(record)
                    writer.writerow(record[0])
                    detail.flush()
                    print(f"{lang} {index}/{len(samples)} {path.name}: {record[0]['status']}", flush=True)
        finally:
            with summary_path.open("x", encoding="utf-8-sig", newline="") as summary:
                writer = csv.DictWriter(summary, fieldnames=SUMMARY_FIELDS)
                writer.writeheader()
                for lang in ("zh", "en"):
                    writer.writerow(summarize(lang, records))
    print(f"已保存: {detail_path}, {summary_path}")


if __name__ == "__main__":
    main()

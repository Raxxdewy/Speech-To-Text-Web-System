"""Load the model only from disk and reuse it for subsequent requests."""

from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "whisper-small"
_model = None
_lock = Lock()
PrecheckLanguage = Literal["zh", "en", "mixed", "uncertain", "no_speech", "unsupported"]
MIN_SPEECH_SAMPLES = 2 * 16000
DETECTION_WINDOW = 6 * 16000
DETECTION_HOP = 3 * 16000
MIN_LANGUAGE_PROBABILITY = 0.8
CHINESE_TRANSCRIPTION_PROMPT = (
    "以下是中文或中英混合语音的原文转写。中文保留中文，"
    "English words 保留英文原词，不翻译、不将英文音译为中文。"
)


def _load_model():
    """Caller must hold _lock."""
    global _model
    if _model is None:
        if not MODEL_DIR.is_dir():
            raise RuntimeError("模型尚未准备，请先运行模型下载脚本。")
        _model = WhisperModel(str(MODEL_DIR), device="cpu", compute_type="int8", local_files_only=True)
    return _model


def precheck_language(samples) -> PrecheckLanguage:
    """Estimate language across voiced windows before any transcription.

    This is a conservative model estimate, not proof that a clip is monolingual.
    Short code switches inside a window may not be detected.
    """
    with _lock:
        speech = get_speech_timestamps(samples)
        if not speech:
            return "no_speech"
        voiced = np.concatenate([samples[chunk["start"]:chunk["end"]] for chunk in speech])
        if len(voiced) < MIN_SPEECH_SAMPLES:
            return "uncertain"
        model = _load_model()
        languages = set()
        for start in range(0, len(voiced), DETECTION_HOP):
            end = min(start + DETECTION_WINDOW, len(voiced))
            if end - start < MIN_SPEECH_SAMPLES:
                break
            language, probability, _ = model.detect_language(audio=voiced[start:end])
            if probability >= MIN_LANGUAGE_PROBABILITY:
                languages.add(language)
            # Scan the entire clip; do not let confident opening speech hide later languages.
            if end == len(voiced):
                break
        if languages - {"zh", "en"}:
            return "unsupported"
        if languages == {"zh", "en"}:
            return "mixed"
        if languages == {"zh"}:
            return "zh"
        if languages == {"en"}:
            return "en"
        return "uncertain"


def transcribe(samples, language: str, *, preserve_english: bool = False) -> str:
    with _lock:
        options = {}
        if language == "zh" and preserve_english:
            options["initial_prompt"] = CHINESE_TRANSCRIPTION_PROMPT
            options["vad_filter"] = True
        segments, _ = _load_model().transcribe(samples, language=language, task="transcribe", **options)
        return "".join(segment.text for segment in segments).strip()

"""Load the model only from disk and reuse it for subsequent requests."""

from pathlib import Path
from threading import Lock

from faster_whisper import WhisperModel

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "whisper-base"
_model = None
_lock = Lock()


def transcribe(samples, language: str) -> str:
    global _model
    with _lock:
        if _model is None:
            if not MODEL_DIR.is_dir():
                raise RuntimeError("模型尚未准备，请先运行模型下载脚本。")
            _model = WhisperModel(str(MODEL_DIR), device="cpu", compute_type="int8", local_files_only=True)
        segments, _ = _model.transcribe(samples, language=language, task="transcribe")
        return "".join(segment.text for segment in segments).strip()

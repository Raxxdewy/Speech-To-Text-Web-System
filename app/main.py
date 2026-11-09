import logging
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from opencc import OpenCC

from app import asr, audio

app = FastAPI()
STATIC = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")
MAX_FILE_SIZE = 10 * 1024 * 1024
logger = logging.getLogger(__name__)
traditional_to_simplified = OpenCC("t2s")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), language: Literal["zh", "en"] = Form(...)):
    started = time.perf_counter()
    chunks = []
    size = 0
    try:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_FILE_SIZE:
                raise HTTPException(413, "音频文件不能超过 10 MiB。")
            chunks.append(chunk)
    finally:
        await file.close()
    try:
        samples = await run_in_threadpool(audio.decode, b"".join(chunks))
    except audio.InvalidAudio as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        text = await run_in_threadpool(asr.transcribe, samples, language)
        if language == "zh":
            text = traditional_to_simplified.convert(text)
    except Exception as exc:
        logger.exception("Local model failed")
        raise HTTPException(503, "本地模型加载或识别失败，请检查模型是否已准备后重试。") from exc
    return {"text": text, "language": language, "duration_seconds": round(len(samples) / 16000, 2),
            "processing_seconds": round(time.perf_counter() - started, 2)}

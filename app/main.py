import logging
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from opencc import OpenCC

from app import asr, audio
from app.precheck import rejection_for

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
                raise HTTPException(413, "音频文件不能超过 10 MB。")
            chunks.append(chunk)
    finally:
        await file.close()
    try:
        samples = await run_in_threadpool(audio.decode, b"".join(chunks))
    except audio.InvalidAudio as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        detected = await run_in_threadpool(asr.precheck_language, samples)
    except Exception as exc:
        logger.exception("Audio language precheck failed")
        raise HTTPException(503, "音频语言预检失败，本次未进行文字转换。请检查本地模型后重试。") from exc
    rejection = rejection_for(detected, language)
    if rejection:
        return JSONResponse(status_code=422, content={
            "detail": rejection.message, "code": rejection.code, "language": language,
            "detected_language": detected, "suggested_language": rejection.suggested_language,
        })
    try:
        if detected == "mixed":
            text = await run_in_threadpool(asr.transcribe, samples, language, preserve_english=True)
        else:
            text = await run_in_threadpool(asr.transcribe, samples, language)
        if language == "zh":
            text = traditional_to_simplified.convert(text)
    except Exception as exc:
        logger.exception("Local model failed")
        raise HTTPException(503, "本地模型加载或识别失败，请检查模型是否已准备后重试。") from exc
    return {"text": text, "language": language, "detected_language": detected,
            "duration_seconds": round(len(samples) / 16000, 2),
            "processing_seconds": round(time.perf_counter() - started, 2)}

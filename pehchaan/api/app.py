"""Pehchaan API. Voice endpoint now; the face endpoint mounts beside it when the modules merge.

Run:  uvicorn pehchaan.api.app:app --port 8000   (Swagger UI at /docs)
Privacy: uploads are processed in memory; audio is never written to disk or logged.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..common import contract
from ..voice import audio, config

cfg = config.load()
app = FastAPI(title="Pehchaan", version=cfg.model_version,
              description="Screening for AI-generated media. Results are screening results, not proof.")

STATIC = Path(__file__).with_name("static")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/voice/model-info")
def model_info():
    from ..voice.infer import get_detector
    try:
        d = get_detector()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    return {"model_version": d.version, "model": d.name, "selected_by": d.meta.get("selected_by"),
            "bands": {"low": d.bands.low, "high": d.bands.high}, "labels": contract.STATEMENTS, "actions": contract.ACTIONS,
            "window_s": cfg.audio.window_s, "hop_s": cfg.audio.hop_s, "sample_rate": audio.SR,
            "accepted": cfg.api.allowed_ext, "max_upload_mb": cfg.api.max_upload_mb,
            "max_duration_s": cfg.api.max_duration_s}


@app.post("/v1/voice/check")
async def check_voice(file: UploadFile = File(...)):
    from ..voice.infer import get_detector
    ext = Path(file.filename or "").suffix.lower()
    if ext not in cfg.api.allowed_ext:
        raise HTTPException(415, f"unsupported file type {ext!r}; accepted: {cfg.api.allowed_ext}")
    limit = int(cfg.api.max_upload_mb * 1024 * 1024)
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file larger than {cfg.api.max_upload_mb} MB")
    try:
        det = get_detector()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    try:
        return det.check(data)
    except audio.AudioDecodeError as e:
        raise HTTPException(422, f"could not process audio: {e}")

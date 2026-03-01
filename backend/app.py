"""
app.py – StringSync FastAPI backend.

Endpoints:
    GET  /api/health                  — liveness check
    POST /api/analyze-performance     — full model inference

Run with:
    cd c:\\Users\\nihre\\OneDrive\\Desktop\\StringSync
    uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import tempfile
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.inference import analyze

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="StringSync API",
    description="AI-powered string instrument performance analysis.",
    version="1.0.0",
)

# CORS – allow the Vite dev server (and any origin in dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:4173", "http://localhost:3000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Allowed file extensions
_AUDIO_EXTS  = {".wav", ".flac", ".mp3", ".ogg", ".aac"}
_SCORE_EXTS  = {".xml", ".musicxml", ".mxl", ".mid", ".midi"}
_INSTRUMENTS = {"violin", "viola", "cello", "double_bass"}


def _check_ext(filename: str, allowed: set[str], field: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported {field} format '{ext}'. Allowed: {sorted(allowed)}",
        )
    return ext


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health() -> dict:
    """Liveness check — returns {status, version}."""
    return {"status": "ok", "version": "1.0.0"}


@app.post("/api/analyze-performance")
async def analyze_performance(
    audio:      UploadFile = File(..., description="Recorded performance audio (WAV/FLAC/MP3)"),
    score:      UploadFile = File(..., description="Reference score (MusicXML / MIDI)"),
    instrument: str        = Form(..., description="Instrument: violin | viola | cello | double_bass"),
) -> dict:
    """
    Analyse a string instrument performance against a reference score.

    Returns overall_score, pitch_accuracy, rhythm_accuracy, duration_accuracy,
    issues (list), and timeline (per-note list).
    """
    # ── Validate inputs ────────────────────────────────────────────────
    audio_ext = _check_ext(audio.filename or "upload.wav", _AUDIO_EXTS, "audio")
    _check_ext(score.filename or "score.xml", _SCORE_EXTS, "score")

    if instrument not in _INSTRUMENTS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown instrument '{instrument}'. Choose from {sorted(_INSTRUMENTS)}.",
        )

    # ── Write uploads to temp files ────────────────────────────────────
    audio_tmp = score_tmp = None
    try:
        score_ext = Path(score.filename or "score.xml").suffix.lower()

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=audio_ext, prefix="stringsync_audio_"
        ) as af:
            af.write(await audio.read())
            audio_tmp = af.name

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=score_ext, prefix="stringsync_score_"
        ) as sf_:
            sf_.write(await score.read())
            score_tmp = sf_.name

        logger.info(
            "Received request — instrument=%s, audio=%s (%d bytes), score=%s (%d bytes)",
            instrument,
            audio.filename, os.path.getsize(audio_tmp),
            score.filename, os.path.getsize(score_tmp),
        )

        # ── Run inference ──────────────────────────────────────────────
        results = analyze(audio_tmp, score_tmp, instrument)
        return results

    except ValueError as exc:
        # User-facing validation errors from inference
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except Exception as exc:
        logger.exception("Unhandled error during analysis")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc

    finally:
        # Always clean up temp files
        for path in (audio_tmp, score_tmp):
            if path and os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass

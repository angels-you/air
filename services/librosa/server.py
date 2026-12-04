"""HTTP service around analyze.py.

GET  /health      the process is alive
GET  /ready       the numba kernels are compiled, 503 before that
POST /v1/analyze  raw audio bytes (application/octet-stream) -> JSON

Errors: {"error": {"code": "...", "message": "..."}}.
"""

import asyncio
import hmac
import logging
import os
import tempfile
import threading
from contextlib import asynccontextmanager

import librosa
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from analyze import AudioError, analyze, warm_up

MAX_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "209715200"))
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "1"))
QUEUE_TIMEOUT = float(os.getenv("QUEUE_TIMEOUT", "120"))
API_KEY = os.getenv("LIBROSA_API_KEY", "")
if MAX_BYTES <= 0 or MAX_CONCURRENT <= 0 or QUEUE_TIMEOUT <= 0:
    raise ValueError("limits must be positive")

log = logging.getLogger("librosa")
state = {"ready": False, "error": ""}
slots = None


def prepare():
    """Warm librosa up; the service is ready after it."""

    try:
        warm_up()
        state["ready"] = True
    except Exception as exc:  # the reason is shown by /ready
        log.exception("warm-up failed")
        state["error"] = f"{type(exc).__name__}: {exc}"


@asynccontextmanager
async def lifespan(app):
    global slots
    slots = asyncio.Semaphore(MAX_CONCURRENT)
    threading.Thread(target=prepare, daemon=True).start()
    yield


app = FastAPI(title="AIR librosa", version="2.0.0", lifespan=lifespan)


def fail(status, code, message, headers=None):
    """An error answer."""

    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


def info():
    return {"engine": "librosa", "version": librosa.__version__}


@app.get("/health")
async def health():
    return {"status": "ok", **info()}


@app.get("/ready")
async def ready():
    if state["ready"]:
        return {"status": "ready", **info()}
    if state["error"]:
        return fail(503, "model_unavailable", state["error"])
    return fail(503, "not_ready", "warming up")


@app.post("/v1/analyze")
async def analyze_audio(request: Request):
    if API_KEY and not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + API_KEY):
        return fail(401, "unauthorized", "bad or missing bearer token")
    if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/octet-stream":
        return fail(415, "bad_request", "use application/octet-stream with raw audio bytes")
    if not state["ready"]:
        return fail(503, "model_unavailable" if state["error"] else "not_ready", state["error"] or "warming up", {"Retry-After": "5"})

    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BYTES:
        return fail(413, "invalid_audio", "audio file too large")

    with tempfile.TemporaryDirectory(prefix="librosa-upload-") as tmp:
        path = os.path.join(tmp, "input.audio")
        size = 0
        with open(path, "wb") as out:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_BYTES:
                    return fail(413, "invalid_audio", "audio file too large")
                out.write(chunk)
        if size == 0:
            return fail(400, "invalid_audio", "empty audio file")

        # wait for a free slot, bounded
        try:
            await asyncio.wait_for(slots.acquire(), QUEUE_TIMEOUT)
        except asyncio.TimeoutError:
            return fail(429, "busy", "analyzer busy", {"Retry-After": "10"})

        try:
            return await run_in_threadpool(analyze, path)
        except AudioError as exc:
            return fail(504 if exc.code == "timeout" else 422, exc.code, str(exc))
        except Exception:
            log.exception("analysis failed")
            return fail(500, "internal", "audio analysis failed")
        finally:
            slots.release()

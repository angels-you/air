"""HTTP service around condense.py.

GET  /health       the process is alive
GET  /ready        the numba kernels are compiled, 503 before that
POST /v1/condense  raw audio bytes (application/octet-stream) -> JSON

Query of /v1/condense, all optional: block_seconds (5..15), threshold
(0..1), min_keep_seconds (0 or more).

Errors: {"error": {"code": "...", "message": "..."}}.
"""

import asyncio
import hmac
import logging
import math
import os
import tempfile
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from condense import BLOCK_RANGE, VERSION, AudioError, condense, warm_up

MAX_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "209715200"))
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "1"))
QUEUE_TIMEOUT = float(os.getenv("QUEUE_TIMEOUT", "120"))
API_KEY = os.getenv("CONDENSE_API_KEY", "")
if MAX_BYTES <= 0 or MAX_CONCURRENT <= 0 or QUEUE_TIMEOUT <= 0:
    raise ValueError("limits must be positive")

log = logging.getLogger("condense")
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


app = FastAPI(title="AIR condense", version=VERSION, lifespan=lifespan)


def fail(status, code, message, headers=None):
    """An error answer."""

    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


def info():
    return {"engine": "condense", "version": VERSION}


def option(request, name, low, high):
    """A number of the query within [low, high], None when absent; ValueError when bad."""

    raw = request.query_params.get(name)
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < low or value > high:
        raise ValueError(f"{name} must be a number from {low:g} to {high:g}")
    return value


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


@app.post("/v1/condense")
async def condense_audio(request: Request):
    if API_KEY and not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + API_KEY):
        return fail(401, "unauthorized", "bad or missing bearer token")
    if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/octet-stream":
        return fail(415, "bad_request", "use application/octet-stream with raw audio bytes")
    try:
        block = option(request, "block_seconds", *BLOCK_RANGE)
        threshold = option(request, "threshold", 0.01, 1.0)
        min_keep = option(request, "min_keep_seconds", 0.0, 86400.0)
    except ValueError as exc:
        return fail(400, "bad_request", str(exc))
    if not state["ready"]:
        return fail(503, "model_unavailable" if state["error"] else "not_ready", state["error"] or "warming up", {"Retry-After": "5"})

    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BYTES:
        return fail(413, "invalid_audio", "audio file too large")

    with tempfile.TemporaryDirectory(prefix="condense-upload-") as tmp:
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
            return fail(429, "busy", "condenser busy", {"Retry-After": "10"})

        try:
            return await run_in_threadpool(condense, path, block, threshold, min_keep)
        except AudioError as exc:
            return fail(504 if exc.code == "timeout" else 422, exc.code, str(exc))
        except Exception:
            log.exception("condensing failed")
            return fail(500, "internal", "condensing failed")
        finally:
            slots.release()

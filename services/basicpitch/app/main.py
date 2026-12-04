import asyncio
import hmac
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .engine import AudioError, Engine, MODEL, RATE


def env_int(key, default, minimum, maximum):
    value = int(os.getenv(key, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"Invalid {key}: expected {minimum}..{maximum}")
    return value


MAX_BYTES = env_int("BASICPITCH_MAX_UPLOAD_MB", 200, 1, 1024) * 1024 * 1024
MAX_SECONDS = env_int("BASICPITCH_MAX_AUDIO_SECONDS", 1800, 1, 3600)
DECODE_TIMEOUT = env_int("BASICPITCH_DECODE_TIMEOUT", 120, 1, 600)
QUEUE_TIMEOUT = env_int("BASICPITCH_QUEUE_TIMEOUT", 300, 1, 3600)
UPLOAD_TIMEOUT = env_int("BASICPITCH_UPLOAD_TIMEOUT", 120, 1, 600)
API_KEY = os.getenv("BASICPITCH_API_KEY", "")
TYPES = ("application/octet-stream", "audio/mpeg", "audio/wav", "audio/x-wav", "audio/flac",
         "audio/ogg", "audio/mp4", "audio/aac", "audio/webm")


def fail(status, code, message, headers=None):
    """Every error is {"error": {"code", "message"}}."""
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


class Problem(Exception):
    def __init__(self, status, code, message, headers=None):
        self.args = (status, code, message, headers)


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine(env_int("BASICPITCH_THREADS", 4, 1, 64), env_int("BASICPITCH_BATCH", 16, 1, 128))
    app.state.slot = asyncio.Semaphore(1)
    yield


app = FastAPI(title="Basic Pitch note transcription", version="1.0.0", lifespan=lifespan)


@app.exception_handler(Problem)
async def problem(request, exc):
    return fail(*exc.args)


@app.exception_handler(HTTPException)
async def http_problem(request, exc):
    return fail(exc.status_code, "invalid_request" if exc.status_code < 500 else "internal", str(exc.detail))


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(v) for v in first.get("loc", ()))
    return fail(400, "invalid_request", f"{where}: {first.get('msg', 'invalid request')}")


@app.exception_handler(Exception)
async def crash(request, exc):
    return fail(500, "internal", "Transcription failed")


def authorize(request):
    if API_KEY and not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                           ("Bearer " + API_KEY).encode()):
        raise Problem(401, "unauthorized", "Unauthorized")


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/readyz")
def ready(request: Request):
    engine = getattr(request.app.state, "engine", None)
    if not engine:
        raise Problem(503, "not_ready", "Model is not ready")
    return {"status": "ready", "model": MODEL, "version": engine.version}


@app.get("/v1/model")
def info(request: Request):
    authorize(request)
    engine = request.app.state.engine
    return {"model": MODEL, "version": engine.version, "backend": "onnx", "runtime": engine.runtime,
            "device": "cpu", "sample_rate": RATE, "pitch_min_midi": 21, "pitch_max_midi": 108,
            "max_upload_bytes": MAX_BYTES, "max_audio_seconds": MAX_SECONDS}


@app.post("/v1/transcribe")
async def transcribe(request: Request,
                     onset_threshold: float = Query(0.5, gt=0, lt=1),
                     frame_threshold: float = Query(0.3, gt=0, lt=1),
                     minimum_note_ms: float = Query(127.7, ge=10, le=2000),
                     minimum_frequency: Optional[float] = Query(None, gt=0, le=10000),
                     maximum_frequency: Optional[float] = Query(None, gt=0, le=10000),
                     melodia_trick: bool = True, multiple_pitch_bends: bool = False,
                     notes: bool = True, bends: bool = False, midi: bool = True):
    authorize(request)
    if request.headers.get("content-type", "").split(";")[0].strip().lower() not in TYPES:
        raise Problem(415, "invalid_request", "Send raw audio as application/octet-stream")
    try:
        declared = int(request.headers.get("content-length", "0"))
    except ValueError:
        raise Problem(400, "invalid_request", "Bad Content-Length")
    if declared > MAX_BYTES:
        raise Problem(413, "too_large", "Upload too large")
    slot = request.app.state.slot
    try:
        await asyncio.wait_for(slot.acquire(), timeout=QUEUE_TIMEOUT)
    except TimeoutError:
        raise Problem(429, "busy", "Model busy", {"Retry-After": "5"})
    try:
        with tempfile.TemporaryDirectory(prefix="basicpitch-") as temp:
            path = os.path.join(temp, "audio")
            size = 0
            try:
                async with asyncio.timeout(UPLOAD_TIMEOUT):
                    with open(path, "wb") as f:
                        async for chunk in request.stream():
                            size += len(chunk)
                            if size > MAX_BYTES:
                                raise Problem(413, "too_large", "Upload too large")
                            f.write(chunk)
            except TimeoutError:
                raise Problem(408, "timeout", "Upload timed out")
            if size == 0:
                raise Problem(400, "invalid_audio", "Empty audio body")
            try:
                return await run_in_threadpool(
                    request.app.state.engine.analyze, path, MAX_SECONDS, DECODE_TIMEOUT,
                    onset_threshold, frame_threshold, minimum_note_ms, minimum_frequency,
                    maximum_frequency, melodia_trick, multiple_pitch_bends, notes, bends, midi)
            except AudioError as exc:
                raise Problem(422, "invalid_audio", str(exc)) from exc
    finally:
        slot.release()

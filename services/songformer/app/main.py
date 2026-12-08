"""SongFormer service: the sections of one track (intro, verse, pre,
chorus, bridge, instrumental, outro, silence) with the SongFormer model.

One container holds the model and its two music encoders in memory.
POST /v1/structure takes the raw bytes of an audio file and answers the
common structure interface of AIR (services/structure):

    {"provider": "songformer", "duration": 190.5,
     "segments": [{"start": 0, "end": 14, "label": "intro"}, ...]}

The weights are plain folders written by app.download; the server never
touches the network.
"""

import hmac
import logging
import os
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from . import engine
from .weights import REPOS

log = logging.getLogger("songformer")

PROVIDER = "songformer"
RATE = engine.RATE
MAX_BYTES = int(os.getenv("SONGFORMER_MAX_MB", "512")) * 1024 * 1024
MAX_SECONDS = float(os.getenv("SONGFORMER_MAX_SECONDS", "1800"))
DECODE_TIMEOUT = float(os.getenv("SONGFORMER_DECODE_TIMEOUT", "120"))
API_KEY = os.getenv("SONGFORMER_API_KEY", "")

if min(MAX_BYTES, MAX_SECONDS, DECODE_TIMEOUT) < 1:
    raise RuntimeError("songformer limits must be positive")


class Failure(Exception):
    """An error answer: {"error": {"code", "message"}}."""

    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


class State:
    """What the process holds."""

    engine = None
    error = ""
    load_seconds = None
    lock = threading.Lock()  # one track at a time: the encoders take every core


state = State()


def version() -> str:
    """The code and the weights the answers come from."""
    out = "weights " + REPOS["songformer"]["revision"][:12]
    if state.engine is not None and state.engine.revision:
        out = "code " + state.engine.revision[:12] + ", " + out

    return out


def load():
    """Loads the models once; never per request."""
    started = time.monotonic()
    try:
        eng = engine.Engine()
        state.load_seconds = round(time.monotonic() - started, 1)
        state.engine = eng  # last: /readyz answers ready from here on
        log.info("models loaded in %s s (%s)", state.load_seconds, eng.device)
    except Exception as exc:  # the process stays up and says why it is not ready
        state.error = f"{type(exc).__name__}: {exc}"[:300]
        log.error("models not loaded: %s", state.error)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=load, name="load", daemon=True).start()
    yield
    state.engine = None


app = FastAPI(title="AIR songformer", version="1.0.0", lifespan=lifespan)


@app.exception_handler(Failure)
async def on_failure(request: Request, exc: Failure):
    return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, exc.status, headers=exc.headers)


@app.exception_handler(StarletteHTTPException)
async def on_http(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": {"code": "http", "message": str(exc.detail)}}, exc.status_code)


@app.exception_handler(Exception)
async def on_error(request: Request, exc: Exception):
    log.error("request failed: %s", type(exc).__name__)
    return JSONResponse({"error": {"code": "internal", "message": "internal error"}}, 500)


def describe(status: str) -> dict:
    """The health body."""
    eng = state.engine
    out = {"status": status, "provider": PROVIDER, "model": "SongFormer", "version": version(), "device": "", "error": state.error}
    if eng is not None:
        out.update({
            "device": eng.device, "threads": eng.threads, "window_seconds": eng.window,
            "labels": eng.labels, "load_seconds": state.load_seconds, "busy": state.lock.locked(),
        })

    return out


@app.get("/healthz")
async def healthz():
    """The process is up."""
    return {"status": "ok", "provider": PROVIDER}


@app.get("/readyz")
async def readyz():
    """The models are in memory."""
    if state.engine is None:
        return JSONResponse(describe("failed" if state.error else "loading"), 503)

    return describe("ready")


def authenticate(request: Request):
    if API_KEY and not hmac.compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {API_KEY}".encode()
    ):
        raise Failure(401, "unauthorized", "invalid API key", {"WWW-Authenticate": "Bearer"})


def decode(path: str) -> np.ndarray:
    """24 kHz mono float32 of a local file. A time limit, no network."""

    command = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
               "-i", path, "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(RATE),
               "-t", str(MAX_SECONDS + 1), "-f", "f32le", "pipe:1"]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=DECODE_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise Failure(422, "invalid_audio", "audio decoding timed out")
    if result.returncode or not result.stdout:
        raise Failure(422, "invalid_audio", "unsupported, invalid or empty audio")

    wave = np.frombuffer(result.stdout, dtype="<f4")
    if len(wave) > MAX_SECONDS * RATE:
        raise Failure(413, "too_long", f"audio is longer than {MAX_SECONDS:g} s")
    if len(wave) < engine.MIN_SECONDS * RATE:
        raise Failure(422, "too_short", f"audio is shorter than {engine.MIN_SECONDS:g} s")
    if not np.isfinite(wave).all():
        raise Failure(422, "invalid_audio", "audio has non-finite samples")

    return wave


def infer(path: str) -> dict:
    """Decodes the file and finds its sections."""
    started = time.monotonic()
    wave = decode(path)

    eng = state.engine
    result = eng.analyze(wave)

    return {
        "provider": PROVIDER,
        "duration": result["duration"],
        "segments": result["segments"],
        "model": "SongFormer",
        "version": version(),
        "device": eng.device,
        "window_seconds": eng.window,
        "confidence_type": "mean_softmax_probability",
        "processing_ms": round((time.monotonic() - started) * 1000),
    }


@app.post("/v1/structure")
async def structure(request: Request):
    """Raw binary audio body, not multipart; times in seconds."""

    authenticate(request)
    if state.engine is None:
        if state.error:
            raise Failure(503, "model_unavailable", state.error)
        raise Failure(503, "not_ready", "models are loading")
    if request.headers.get("content-type", "").split(";")[0].lower().startswith("multipart/"):
        raise Failure(415, "bad_request", "send raw audio bytes, not multipart")

    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            size = int(declared)
        except ValueError:
            raise Failure(400, "bad_request", "invalid content length")
        if size > MAX_BYTES:
            raise Failure(413, "too_large", "audio file too large")

    if not state.lock.acquire(blocking=False):
        raise Failure(429, "busy", "a track is being analyzed", {"Retry-After": "10"})

    try:
        with tempfile.TemporaryDirectory(prefix="songformer-") as directory:
            path = os.path.join(directory, "audio")
            total = 0
            with open(path, "wb") as f:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise Failure(413, "too_large", "audio file too large")
                    f.write(chunk)
            if not total:
                raise Failure(400, "bad_request", "empty audio body")

            try:
                return await run_in_threadpool(infer, path)
            except Failure:
                raise
            except Exception as exc:
                log.error("inference failed: %s: %s", type(exc).__name__, str(exc)[:200])
                raise Failure(500, "internal", "inference failed")
    except ClientDisconnect:
        raise Failure(400, "cancelled", "client disconnected")
    finally:
        state.lock.release()


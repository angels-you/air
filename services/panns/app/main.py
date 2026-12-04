import asyncio
import hmac
import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from .engine import AudioError, CLASSES, DIM, Engine, MODEL, RATE


def env_int(key, default, minimum, maximum):
    value = int(os.getenv(key, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"Invalid {key}: expected {minimum}..{maximum}")
    return value


MAX_BYTES = env_int("PANNS_MAX_UPLOAD_MB", 256, 1, 1024) * 1024 * 1024
MAX_SECONDS = env_int("PANNS_MAX_AUDIO_SECONDS", 1800, 1, 7200)
WINDOW = env_int("PANNS_WINDOW_SECONDS", 10, 1, 30)
DECODE_TIMEOUT = env_int("PANNS_DECODE_TIMEOUT", 120, 1, 600)
QUEUE_TIMEOUT = env_int("PANNS_QUEUE_TIMEOUT", 120, 1, 600)
UPLOAD_TIMEOUT = env_int("PANNS_UPLOAD_TIMEOUT", 60, 1, 600)
API_KEY = os.getenv("PANNS_API_KEY", "")


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine(os.getenv("PANNS_DEVICE", "cpu"), env_int("PANNS_THREADS", 4, 1, 64))
    app.state.slot = asyncio.Semaphore(1)
    yield


app = FastAPI(title="PANNs audio tagging", version="1.0.0", lifespan=lifespan)


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/readyz")
def ready(request: Request):
    if not getattr(request.app.state, "engine", None):
        raise HTTPException(503, "Model is not ready")
    return {"status": "ready", "model": MODEL, "version": request.app.state.engine.version}


@app.get("/v1/model")
def info(request: Request):
    engine = request.app.state.engine
    return {"model": MODEL, "version": engine.version, "packages": engine.packages,
            "device": engine.device, "sample_rate": RATE, "classes": CLASSES, "embedding_dim": DIM,
            "max_upload_bytes": MAX_BYTES, "max_audio_seconds": MAX_SECONDS,
            "window_seconds": WINDOW}


@app.post("/v1/analyze")
async def analyze(request: Request, top_k: int = Query(20, ge=1, le=527),
                  embedding: bool = True, segments: bool = False,
                  segment_top_k: int = Query(5, ge=1, le=527)):
    if API_KEY and not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                           ("Bearer " + API_KEY).encode()):
        raise HTTPException(401, "Unauthorized")
    if request.headers.get("content-type", "").split(";")[0].lower() not in (
            "application/octet-stream", "audio/mpeg", "audio/wav", "audio/x-wav", "audio/flac",
            "audio/ogg", "audio/mp4", "audio/aac", "audio/webm"):
        raise HTTPException(415, "Send raw audio as application/octet-stream")
    if int(request.headers.get("content-length", "0")) > MAX_BYTES:
        raise HTTPException(413, "Upload too large")
    slot = request.app.state.slot
    try:
        await asyncio.wait_for(slot.acquire(), timeout=QUEUE_TIMEOUT)
    except TimeoutError:
        raise HTTPException(429, "Model busy", headers={"Retry-After": "5"})
    try:
        with tempfile.TemporaryDirectory(prefix="panns-") as temp:
            path = os.path.join(temp, "audio")
            size = 0
            try:
                async with asyncio.timeout(UPLOAD_TIMEOUT):
                    with open(path, "wb") as f:
                        async for chunk in request.stream():
                            size += len(chunk)
                            if size > MAX_BYTES:
                                raise HTTPException(413, "Upload too large")
                            f.write(chunk)
            except TimeoutError:
                raise HTTPException(408, "Upload timed out")
            if size == 0:
                raise HTTPException(400, "Empty audio body")
            try:
                return await run_in_threadpool(request.app.state.engine.analyze, path, top_k,
                                               embedding, segments, segment_top_k, MAX_SECONDS, WINDOW, DECODE_TIMEOUT)
            except AudioError as exc:
                raise HTTPException(422, str(exc)) from exc
    finally:
        slot.release()

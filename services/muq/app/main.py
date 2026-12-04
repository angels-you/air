"""MuQ and MuQ-MuLan as one local HTTP service.

One request per track returns three things that never mix:

  muq    mean pooled MuQ hidden states (1024-d), a music embedding space
  mulan  mean pooled MuQ-MuLan audio latents (512-d), a joint music-text
         space, a different vector space from muq
  tags   cosine similarity of the mulan vector and the label prompts the
         caller sends (genres, moods, ...). Not probabilities.

The weights are plain folders written by app.download; the server never
touches the network. A label prompt is embedded once per process and kept
in memory: sending the same dictionaries with every track costs nothing
after the first.
"""

import hashlib
import hmac
import json
import os
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from importlib import metadata

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import engine
from .weights import REPOS

RATE = engine.RATE
MAX_BYTES = int(os.getenv("MUQ_MAX_BYTES", str(512 << 20)))
MAX_SECONDS = float(os.getenv("MUQ_MAX_SECONDS", "1800"))
DECODE_TIMEOUT = float(os.getenv("MUQ_DECODE_TIMEOUT", "120"))
TOP_K = int(os.getenv("MUQ_TOP_K", "10"))
KEY = os.getenv("MUQ_API_KEY", "")
MAX_LABELS = int(os.getenv("MUQ_MAX_LABELS", "2000"))


class Fail(Exception):
    """An error answer: {"code": .., "message": ..} with an http status."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class State:
    """What the process holds."""

    def __init__(self):
        self.engine = None
        self.error = ""
        self.load_seconds = None
        self.lock = threading.Lock()  # one inference at a time


S = State()


def read_labels(raw: str) -> dict:
    """The label sets of a request: {set: [(label, prompt)]}.

    raw is json {"genres": [{"label": "pop", "prompt": "pop music"}], ...};
    a label without a prompt is scored by its own text.
    """
    if not raw.strip():
        return {}

    try:
        doc = json.loads(raw)
    except ValueError:
        raise Fail(422, "invalid_request", "labels is not json")

    if not isinstance(doc, dict):
        raise Fail(422, "invalid_request", "labels must be an object of label lists")

    sets, total = {}, 0
    for name, items in doc.items():
        if not isinstance(items, list):
            raise Fail(422, "invalid_request", f"labels.{name} must be a list")

        pairs, seen = [], set()
        for item in items:
            if isinstance(item, str):
                item = {"label": item}
            if not isinstance(item, dict):
                raise Fail(422, "invalid_request", f"labels.{name} items must be objects")

            label = str(item.get("label") or "").strip()
            prompt = str(item.get("prompt") or "").strip() or label.replace("_", " ")
            if not label or label in seen:
                continue
            if len(prompt) > 256:
                raise Fail(422, "invalid_request", f"prompt of {name}/{label} longer than 256 characters")

            seen.add(label)
            pairs.append((label, prompt))

        if pairs:
            sets[str(name)] = pairs
            total += len(pairs)

    if total > MAX_LABELS:
        raise Fail(422, "invalid_request", f"more than {MAX_LABELS} labels")

    return sets


def labels_hash(sets: dict) -> str:
    """sha256 of the label sets: names the dictionaries a result was scored on."""
    body = json.dumps({k: sets[k] for k in sorted(sets)}, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def load():
    """Load the models, once."""
    started = time.monotonic()
    try:
        eng = engine.Engine()
        S.engine = eng
        S.load_seconds = round(time.monotonic() - started, 1)
    except Exception as e:  # the process stays up and says why it is not ready
        S.error = f"{type(e).__name__}: {e}"


@asynccontextmanager
async def lifespan(app):
    """Start loading in the background so /healthz answers at once."""
    threading.Thread(target=load, name="load", daemon=True).start()
    yield


app = FastAPI(title="AIR MuQ service", version="2.0.0", lifespan=lifespan)


@app.exception_handler(Fail)
async def on_fail(request: Request, e: Fail):
    """Fail -> json."""
    return JSONResponse({"code": e.code, "message": e.message}, status_code=e.status)


@app.exception_handler(RequestValidationError)
async def on_invalid(request: Request, e: RequestValidationError):
    """Bad form or body -> json."""
    return JSONResponse({"code": "invalid_request", "message": str(e.errors())[:300]}, status_code=422)


async def auth(authorization: str | None = Header(default=None)):
    """Optional bearer token."""
    if KEY and not hmac.compare_digest((authorization or "").encode(), ("Bearer " + KEY).encode()):
        raise Fail(401, "unauthorized", "invalid api key")


def ready_engine() -> "engine.Engine":
    """The loaded engine or 503."""
    if S.engine is None:
        raise Fail(503, "not_ready", S.error or "models are loading")

    return S.engine


def describe() -> dict:
    """Models and revisions of the process."""
    eng = S.engine
    out = {
        "status": "ready",
        "device": eng.device,
        "threads": eng.threads,
        "version": metadata.version("muq"),
        "load_seconds": S.load_seconds,
        "models": {},
        "cached_prompts": len(eng.texts),
    }
    for name in eng.names:
        out["models"][name] = {"id": REPOS[name]["id"], "revision": REPOS[name]["revision"]}

    return out


@app.get("/healthz")
def healthz():
    """The process is up."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    """The models are in memory."""
    ready_engine()
    return describe()


async def decode(file: UploadFile) -> np.ndarray:
    """The upload as mono float32 at 24 kHz. ffmpeg reads a local temp file only."""
    try:
        with tempfile.TemporaryDirectory(prefix="muq-") as tmp:
            src = os.path.join(tmp, "audio")
            size = 0
            with open(src, "wb") as dst:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise Fail(413, "too_large", f"audio larger than {MAX_BYTES} bytes")
                    dst.write(chunk)

            if size == 0:
                raise Fail(422, "invalid_audio", "empty upload")

            def convert() -> bytes:
                cmd = [
                    "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                    "-i", src, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(RATE),
                    "-t", str(MAX_SECONDS + 1), "-f", "f32le", "pipe:1",
                ]
                try:
                    return subprocess.run(cmd, capture_output=True, timeout=DECODE_TIMEOUT, check=True).stdout
                except subprocess.TimeoutExpired:
                    raise Fail(408, "timeout", "audio decoding timed out")
                except subprocess.CalledProcessError as e:
                    raise Fail(422, "invalid_audio", "audio decoding failed: " + e.stderr.decode("utf-8", "replace")[-200:].strip())

            raw = await run_in_threadpool(convert)
    finally:
        await file.close()

    wave = np.frombuffer(raw, dtype="<f4")
    if len(wave) > MAX_SECONDS * RATE:
        raise Fail(413, "too_long", f"audio longer than {MAX_SECONDS:g} s")
    if len(wave) < engine.MIN_SECONDS * RATE:
        raise Fail(422, "too_short", f"audio shorter than {engine.MIN_SECONDS:g} s")
    if not np.isfinite(wave).all():
        raise Fail(422, "invalid_audio", "audio has non-finite samples")

    return wave


def top(pairs: list, k: int) -> list:
    """The k best labels of a set, best first; k <= 0 keeps all."""
    pairs = sorted(pairs, key=lambda x: x["score"], reverse=True)
    return pairs[:k] if k > 0 else pairs


def analyze_wave(wave: np.ndarray, sets: dict, segments: bool, top_k: int) -> dict:
    """Run both models on one track."""
    eng = ready_engine()
    started = time.monotonic()
    out = {
        "version": metadata.version("muq"),
        "device": eng.device,
        "sample_rate": RATE,
        "duration": round(len(wave) / RATE, 3),
        "muq": None,
        "mulan": None,
        "tags": None,
        "timings_ms": {},
        "warnings": [],
    }

    with S.lock:
        if eng.muq is not None:
            t = time.monotonic()
            out["muq"] = eng.embed_muq(wave, segments)
            out["timings_ms"]["muq"] = int((time.monotonic() - t) * 1000)

        if eng.mulan is not None:
            t = time.monotonic()
            res = eng.embed_mulan(wave, segments)
            clips = res.pop("clips")
            out["mulan"] = res
            out["timings_ms"]["mulan"] = int((time.monotonic() - t) * 1000)

            if sets:
                t = time.monotonic()
                scores = eng.score(clips, np.asarray(res["vector"], dtype=np.float32), sets)
                out["tags"] = {
                    "score_type": "cosine_similarity",
                    "labels_hash": labels_hash(sets),
                    "top_k": top_k,
                    "sets": {name: top(pairs, top_k) for name, pairs in scores.items()},
                }
                out["timings_ms"]["tags"] = int((time.monotonic() - t) * 1000)
        elif sets:
            out["warnings"].append("mulan is not loaded (MUQ_MODELS): zero-shot tags skipped")

    out["elapsed_ms"] = int((time.monotonic() - started) * 1000)
    return out


@app.post("/v1/analyze", dependencies=[Depends(auth)])
async def analyze(file: UploadFile = File(...), labels: str = Form(""), segments: bool = Form(False), top_k: int = Form(TOP_K)):
    """Embeddings of both models and the zero-shot tags of one track."""
    ready_engine()
    sets = read_labels(labels)
    wave = await decode(file)
    try:
        return await run_in_threadpool(analyze_wave, wave, sets, segments, top_k)
    except engine.BadOutput as e:
        raise Fail(500, "bad_output", str(e))


class TextRequest(BaseModel):
    """Texts to embed in the MuQ-MuLan space."""

    texts: list[str] = Field(min_length=1, max_length=256)


@app.post("/v1/text", dependencies=[Depends(auth)])
def text(req: TextRequest):
    """MuQ-MuLan text embeddings (text to music search in the mulan space)."""
    eng = ready_engine()
    if eng.mulan is None:
        raise Fail(503, "model_unavailable", "mulan is not loaded (MUQ_MODELS)")
    if any(not t.strip() or len(t) > 512 for t in req.texts):
        raise Fail(422, "invalid_request", "texts must have 1..512 characters")

    try:
        with S.lock:
            vectors = eng.embed_texts(req.texts)
    except engine.BadOutput as e:
        raise Fail(500, "bad_output", str(e))

    return {
        "model": REPOS["mulan"]["id"],
        "revision": REPOS["mulan"]["revision"],
        "dimensions": int(vectors.shape[1]),
        "normalized": True,
        "vectors": vectors.tolist(),
    }

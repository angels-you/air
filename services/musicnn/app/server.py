"""HTTP API of the musicnn service. The models are loaded once at import."""
import hmac
import os
import tempfile
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from .audio import AudioError, decode
from .inference import MIN_SAMPLES, SR, SUPPORTED, WINDOW_SECONDS, Model, library_version, preprocess, warm

app = Flask(__name__)

MAX_BYTES = int(os.getenv("MUSICNN_MAX_MB", "400")) * 1024 * 1024
MAX_SECONDS = int(os.getenv("MUSICNN_MAX_SECONDS", "1800"))
QUEUE_SECONDS = float(os.getenv("MUSICNN_QUEUE_SECONDS", "120"))
THREADS = int(os.getenv("MUSICNN_THREADS", "4"))
BATCH = int(os.getenv("MUSICNN_BATCH", "8"))
TOKEN = os.getenv("MUSICNN_TOKEN", "")
if MAX_BYTES < 1 or not 1 <= MAX_SECONDS <= 7200 or THREADS < 1 or not 1 <= BATCH <= 128:
    raise ValueError("invalid MUSICNN_* limits")

NAMES = list(dict.fromkeys(x.strip() for x in os.getenv("MUSICNN_MODELS", "MSD_musicnn,MTT_musicnn").split(",") if x.strip()))
if not NAMES or any(n not in SUPPORTED for n in NAMES):
    raise ValueError("invalid MUSICNN_MODELS")

# a missing checkpoint fails the start: the service never answers without its models
MODELS = {name: Model(name, THREADS, BATCH) for name in NAMES}
# the first mel spectrogram compiles librosa's numba code and the first session run
# builds the TensorFlow kernels: pay for both before the server is ready
warm(MODELS.values())
VERSION = library_version()
REVISION = os.getenv("MUSICNN_REVISION", "")
GATE = threading.BoundedSemaphore(1)


def error(message, status, code=""):
    """JSON error answer."""
    return jsonify(error=message, code=code), status


@app.errorhandler(HTTPException)
def http_error(exc):
    """Errors of flask as JSON."""
    return error(exc.description, exc.code)


def authorized():
    """Bearer token check, open when MUSICNN_TOKEN is empty."""
    return not TOKEN or hmac.compare_digest(
        request.headers.get("Authorization", "").encode(), ("Bearer " + TOKEN).encode()
    )


def describe():
    """The loaded models."""
    return [
        {"name": m.name, "dataset": m.dataset, "labels": m.labels, "embedding_dim": m.dimensions}
        for m in MODELS.values()
    ]


@app.get("/healthz")
def health():
    """Readiness: answered only after every model is restored."""
    return jsonify(status="ok", ready=True, models=NAMES, library="musicnn", version=VERSION, revision=REVISION)


@app.get("/v1/models")
def model_list():
    """Models and their tag vocabularies."""
    if not authorized():
        return error("unauthorized", 401, "unauthorized")
    return jsonify(models=describe())


def flag(name, default):
    """Boolean query parameter."""
    value = request.args.get(name, default).lower()
    if value not in ("true", "false", "1", "0"):
        raise ValueError(f"invalid {name}")
    return value in ("true", "1")


@app.post("/v1/analyze")
def analyze():
    """Tags and embeddings of the uploaded audio (raw request body)."""
    if not authorized():
        return error("unauthorized", 401, "unauthorized")
    try:
        selected = [n for n in dict.fromkeys(request.args.get("models", ",".join(NAMES)).split(",")) if n]
        if not selected or any(n not in MODELS for n in selected):
            raise ValueError("model not loaded")
        embeddings, taggram = flag("embeddings", "true"), flag("taggram", "false")
    except ValueError as exc:
        return error(str(exc), 400, "bad_request")

    # one track at a time: the others wait in line
    if not GATE.acquire(timeout=QUEUE_SECONDS):
        return error("busy, retry later", 429, "busy")
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="musicnn-") as folder:
            path = Path(folder) / "audio.upload"
            size = 0
            with path.open("wb") as target:
                while True:
                    chunk = request.stream.read(65536)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_BYTES:
                        return error("upload too large", 413, "too_large")
                    target.write(chunk)
            if not size:
                return error("empty audio", 400, "invalid_audio")
            audio = decode(path, MAX_SECONDS, MIN_SAMPLES)
        patches, starts = preprocess(audio)
        result = [MODELS[n].predict(patches, embeddings, taggram) for n in selected]
        return jsonify(
            library="musicnn",
            version=VERSION,
            revision=REVISION,
            duration_seconds=round(len(audio) / SR, 3),
            analyzed_seconds=round(len(patches) * WINDOW_SECONDS, 3),
            sample_rate=SR,
            window_seconds=round(WINDOW_SECONDS, 3),
            windows=len(patches),
            window_starts_seconds=starts if taggram else None,
            models=result,
            elapsed_ms=round((time.monotonic() - start) * 1000),
        )
    except AudioError as exc:
        return error(str(exc), 422, exc.code)
    except HTTPException:
        raise
    except Exception:
        app.logger.exception("analysis failed")
        return error("analysis failed", 500, "internal")
    finally:
        GATE.release()

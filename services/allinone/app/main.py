"""All-In-One music structure service: beats, downbeats, bars and sections.

One process, one model in memory, one track at a time. The model is the
Harmonix ensemble of all-in-one-infer; it separates the track with HTDemucs
inside and reads the four stems. Nothing is kept after a request.
"""

import asyncio
import hmac
import logging
import math
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

log = logging.getLogger("uvicorn.error")

DEVICE = os.getenv("ALLINONE_DEVICE", "cpu")
MODEL = os.getenv("ALLINONE_MODEL", "harmonix-all")
DEMUCS = "htdemucs"  # the stems the structure model was trained on
STEMS = ("bass", "drums", "other", "vocals")
THREADS = int(os.getenv("ALLINONE_THREADS", "4"))
MAX_BYTES = int(os.getenv("ALLINONE_MAX_BYTES", "419430400"))
MAX_SECONDS = int(os.getenv("ALLINONE_MAX_SECONDS", "1800"))
MIN_SECONDS = 5
API_KEY = os.getenv("ALLINONE_API_KEY", "")
WORK = os.getenv("ALLINONE_WORK", "/work")
PRELOAD = os.getenv("ALLINONE_PRELOAD", "true").lower() not in {"0", "false", "no"}
FORMATS = "wav,mp3,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2,aac,matroska,webm,aiff"
MODELS = {"harmonix-all", *(f"harmonix-fold{i}" for i in range(8))}

if min(THREADS, MAX_BYTES, MAX_SECONDS) <= 0 or MODEL not in MODELS or DEVICE not in {"cpu", "cuda", "auto"}:
    raise ValueError("invalid ALLINONE configuration")


class Fail(Exception):
    """An error answer: http status, machine code, text."""

    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


class State:
    """The loaded model and what is known about it."""

    def __init__(self):
        self.session = None
        self.error = ""
        self.loading = False
        self.version = ""
        self.device = DEVICE
        self.mutex = threading.Lock()


state = State()
lock = asyncio.Lock()


def load():
    """Loads the structure model and the separator once; later calls are free."""
    with state.mutex:
        if state.session is not None:
            return state.session

        state.loading, state.error = True, ""
        try:
            import torch
            import allin1_infer
            from allin1_infer import AllInOneSession

            torch.set_num_threads(THREADS)
            session = AllInOneSession(model=MODEL, device=DEVICE, demucs_model=DEMUCS)
            try:
                session.load()
                session._demucs_provider.model  # the separator loads lazily: do it now
            except Exception:
                session.close()
                raise

            state.version = allin1_infer.__version__
            state.device = str(session.device)
            state.session = session
            log.info("allinone: %s and %s loaded on %s", MODEL, DEMUCS, state.device)
            return session
        except Exception as exc:
            state.error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("allinone: model load failed")
            raise
        finally:
            state.loading = False


def preload():
    """Background load at startup; the error stays in the state."""
    try:
        load()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    Path(WORK).mkdir(parents=True, exist_ok=True)
    if PRELOAD:
        threading.Thread(target=preload, daemon=True).start()
    yield


app = FastAPI(title="All-In-One Structure API", version="2.0.0", lifespan=lifespan)


@app.exception_handler(Fail)
async def on_fail(_: Request, exc: Fail):
    return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status, headers=exc.headers)


def peak_rss_mb() -> float:
    """Peak resident memory of the process (ru_maxrss: bytes on macOS, KiB on Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)


def normalize(src: Path, dst: Path) -> float:
    """Decodes an upload to 44.1 kHz stereo PCM (the rate the model expects), returns seconds."""
    try:
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS,
            "-i", str(src), "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-t", str(MAX_SECONDS + 1), "-ac", "2", "-ar", "44100",
            "-c:a", "pcm_s16le", str(dst),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180)
        with wave.open(str(dst), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
    except subprocess.TimeoutExpired as exc:
        raise Fail(422, "invalid_audio", "decoding timed out") from exc
    except (subprocess.SubprocessError, OSError, EOFError, ValueError, wave.Error) as exc:
        raise Fail(422, "invalid_audio", "invalid or unsupported audio") from exc

    if duration > MAX_SECONDS:
        raise Fail(413, "too_long", f"audio is longer than {MAX_SECONDS} s")
    if duration < MIN_SECONDS:
        raise Fail(422, "too_short", f"audio is shorter than {MIN_SECONDS} s")

    return duration


def finite(value):
    """A finite float or None."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None

    return f if math.isfinite(f) else None


def strength(activation, times, fps):
    """Mean activation at the given times, None without times."""
    if activation is None or not fps or not len(times):
        return None

    n = len(activation)
    picks = [float(activation[min(n - 1, max(0, round(t * fps)))]) for t in times]
    return finite(round(sum(picks) / len(picks), 4))


def describe(result, duration: float) -> dict:
    """Maps the model result to the answer; frame activations are only aggregated."""
    fps = result.activation_fps
    act = result.activations or {}
    labels = act.get("label")  # (labels, frames) softmax
    bounds = act.get("segment")  # (frames,) sigmoid

    segments = []
    for s in result.segments:
        start, end = finite(s.start), finite(s.end)
        if start is None or end is None or end <= start:
            continue

        seg = {"start": round(start, 3), "end": round(min(end, duration), 3), "label": str(s.label).lower()}
        if labels is not None and fps:
            from allin1_infer import HARMONIX_LABELS

            a, b = int(round(start * fps)), int(round(end * fps))
            frames = labels[:, a:max(b, a + 1)]
            if frames.shape[1] and str(s.label) in HARMONIX_LABELS:
                # the mean label probability the model itself decided on
                c = finite(frames[HARMONIX_LABELS.index(str(s.label))].mean())
                if c is not None:
                    seg["confidence"] = round(c, 4)
        if bounds is not None and fps and start > 0:
            a = int(round(start * fps))
            w = bounds[max(0, a - 50):a + 51]  # the peak within 0.5 s of the boundary
            if len(w):
                p = finite(w.max())
                if p is not None:
                    seg["boundary"] = round(p, 4)
        segments.append(seg)

    beats = [round(float(x), 3) for x in result.beats]
    downbeats = [round(float(x), 3) for x in result.downbeats]

    return {
        "bpm": finite(result.bpm) if result.bpm is not None else None,
        "beats": beats,
        "downbeats": downbeats,
        "beat_positions": [int(x) for x in result.beat_positions],
        "beat_strength": strength(act.get("beat"), beats, fps),
        "downbeat_strength": strength(act.get("downbeat"), downbeats, fps),
        "segments": segments,
    }


def infer(work: Path, stems: bool = False) -> dict:
    """Runs one track: decode, separate (or take the uploaded stems), structure model, postprocessing."""
    start = time.monotonic()

    if stems:
        # the four stems of an earlier htdemucs run: no separation here
        lengths = {name: normalize(work / name, work / f"{name}.wav") for name in STEMS}
        duration = min(lengths.values())
        if max(lengths.values()) - duration > 0.5:
            raise Fail(422, "invalid_audio", "the stems differ in length")
    else:
        duration = normalize(work / "input", work / "audio.wav")

    try:
        session = load()
    except Exception as exc:
        raise Fail(503, "model_unavailable", f"model is not loaded: {state.error}") from exc

    try:
        options = dict(demix_dir=str(work / "demix"), spec_dir=str(work / "spec"),
                       keep_byproducts=False, multiprocess=False, include_activations=True)
        if stems:
            from allin1_infer import StemsInput

            given = StemsInput(**{name: work / f"{name}.wav" for name in STEMS}, identifier="audio")
            result = session.infer(stems_input=given, **options)
        else:
            result = session.infer(str(work / "audio.wav"), **options)
        out = describe(result, duration)
    except Exception as exc:
        log.exception("allinone: inference failed")
        raise Fail(500, "inference_failed", f"{type(exc).__name__}: {exc}"[:300]) from exc

    out.update({
        "model": MODEL, "version": state.version, "separator": "uploaded_stems" if stems else DEMUCS,
        "device": state.device, "duration": round(duration, 3),
        "processing_ms": round((time.monotonic() - start) * 1000),
    })

    return out


def info(status: str) -> dict:
    """The state of the service for the health routes."""
    return {
        "status": status, "model": MODEL, "version": state.version, "separator": DEMUCS,
        "device": state.device, "model_loaded": state.session is not None, "loading": state.loading,
        "busy": lock.locked(), "error": state.error, "peak_rss_mb": peak_rss_mb(),
    }


@app.get("/healthz")
async def healthz():
    """Liveness: the process answers."""
    return info("ok")


@app.get("/readyz")
async def readyz():
    """Readiness: the structure model and the separator are in memory."""
    if state.session is None:
        return JSONResponse(info("loading" if state.loading or not state.error else "failed"), status_code=503)

    return info("ready")


def admit(request: Request):
    """The checks every analysis starts with."""
    if API_KEY and not hmac.compare_digest(request.headers.get("authorization", "").encode(), f"Bearer {API_KEY}".encode()):
        raise Fail(401, "unauthorized", "unauthorized")
    if state.session is None and (state.loading or PRELOAD and not state.error):
        raise Fail(503, "not_ready", "model is loading", {"Retry-After": "10"})
    if lock.locked():
        raise Fail(429, "busy", "another track is being analyzed", {"Retry-After": "30"})


@app.post("/v1/analyze")
async def analyze(request: Request):
    """Raw audio bytes in, beats and sections out."""
    admit(request)
    if "multipart" in request.headers.get("content-type", "").lower():
        raise Fail(415, "unsupported_media", "send raw audio bytes, not multipart")

    async with lock:
        with tempfile.TemporaryDirectory(prefix="allinone-", dir=WORK) as tmp:
            work = Path(tmp)
            size = 0
            with (work / "input").open("wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise Fail(413, "too_large", "audio exceeds the upload limit")
                    f.write(chunk)
            if not size:
                raise Fail(422, "invalid_audio", "empty audio")

            return await run_in_threadpool(infer, work)


@app.post("/v1/analyze-stems")
async def analyze_stems(request: Request):
    """The four htdemucs stems (multipart fields bass, drums, other, vocals) in, the same answer out.

    Skips the separation, most of the time of /v1/analyze. The stems must
    come from htdemucs: the structure model was trained on its output.
    """
    admit(request)
    if "multipart/form-data" not in request.headers.get("content-type", "").lower():
        raise Fail(415, "unsupported_media", "send multipart/form-data with bass, drums, other and vocals")
    if int(request.headers.get("content-length") or 0) > 4 * MAX_BYTES:
        raise Fail(413, "too_large", "stems exceed the upload limit")

    async with lock:
        with tempfile.TemporaryDirectory(prefix="allinone-", dir=WORK) as tmp:
            work = Path(tmp)
            try:
                form = await request.form(max_files=len(STEMS), max_fields=len(STEMS))
            except Exception as exc:
                raise Fail(422, "invalid_audio", "invalid multipart body") from exc

            try:
                for name in STEMS:
                    part = form.get(name)
                    if part is None or isinstance(part, str):
                        raise Fail(422, "invalid_audio", f"stem {name} is missing")

                    size = 0
                    with (work / name).open("wb") as f:
                        while chunk := await part.read(1 << 20):
                            size += len(chunk)
                            if size > MAX_BYTES:
                                raise Fail(413, "too_large", f"stem {name} exceeds the upload limit")
                            f.write(chunk)
                    if not size:
                        raise Fail(422, "invalid_audio", f"stem {name} is empty")
            finally:
                await form.close()

            return await run_in_threadpool(infer, work, True)

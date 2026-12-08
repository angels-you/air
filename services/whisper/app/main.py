"""Whisper service: the language of the vocals of one track, or its lyrics,
with faster-whisper.

One container holds one model in memory. Both calls take the raw audio
bytes (AIR sends a 16 kHz mono WAV: the vocals stem of demucs when there is
one, else the mix).

POST /v1/language listens to a few of the loudest 30 s windows and answers
the language with its probability: no transcription, seconds instead of a
minute. POST /v1/transcribe answers the lyrics with the language, timed
lines and words and the confidence measures of whisper. Segments that look
like hallucinations are dropped (app/guard.py) and reported in "dropped";
lines are never invented or completed.
"""

import asyncio
import hmac
import logging
import math
import os
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from . import guard

log = logging.getLogger("whisper")


def flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("true", "1", "yes", "on")


MODEL = os.getenv("WHISPER_MODEL", "small")
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
COMPUTE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
THREADS = int(os.getenv("WHISPER_CPU_THREADS", "4"))
MAX_JOBS = int(os.getenv("WHISPER_MAX_JOBS", "1"))
MAX_BYTES = int(os.getenv("WHISPER_MAX_MB", "200")) * 1024 * 1024
MAX_SECONDS = int(os.getenv("WHISPER_MAX_SECONDS", "1800"))
DECODE_TIMEOUT = int(os.getenv("WHISPER_DECODE_TIMEOUT", "120"))
OFFLINE = flag("WHISPER_OFFLINE", "false")
API_KEY = os.getenv("WHISPER_API_KEY", "")

# decoding, tuned on sung music (see README, "Настройка под пение")
BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
VAD_FILTER = flag("WHISPER_VAD_FILTER", "false")
LANGUAGE_SEGMENTS = int(os.getenv("WHISPER_LANGUAGE_SEGMENTS", "6"))
# /v1/language: how many windows it listens to, and the mean probability
# under which the language is not claimed (music without a voice gets a
# low, spread out answer)
LANGUAGE_WINDOWS = int(os.getenv("WHISPER_LANGUAGE_WINDOWS", "3"))
LANGUAGE_MIN_PROB = float(os.getenv("WHISPER_LANGUAGE_MIN_PROB", "0.5"))
LIMITS = guard.Limits.from_env()
# Over noise `small` loops to the token limit at every fallback temperature
# (20 s a try on CPU with the 448 tokens of whisper): a shorter limit bounds
# that. A window cut at the limit is continued from its last timestamp.
# Fewer temperatures were tried (0,0.4,0.8): faster, but looped windows of
# real outros then stay looped and are dropped, so the six of whisper stay.
TEMPERATURES = [float(t) for t in os.getenv("WHISPER_TEMPERATURES", "0,0.2,0.4,0.6,0.8,1.0").split(",")]
MAX_NEW_TOKENS = int(os.getenv("WHISPER_MAX_NEW_TOKENS", "192"))
ENERGY_GATE_DB = float(os.getenv("WHISPER_ENERGY_GATE_DB", "-50"))  # dBFS, parts under it are not decoded

RATE = 16000
MIN_SECONDS = 1.0
SILENCE_RMS = 1e-4  # -80 dBFS: digital silence, nothing to transcribe

if min(THREADS, MAX_JOBS, MAX_BYTES, MAX_SECONDS, DECODE_TIMEOUT, BEAM_SIZE, LANGUAGE_SEGMENTS, LANGUAGE_WINDOWS) < 1:
    raise RuntimeError("whisper limits must be positive")
if not 0 <= LANGUAGE_MIN_PROB <= 1:
    raise RuntimeError("WHISPER_LANGUAGE_MIN_PROB must be 0..1")
if not 1 <= MAX_NEW_TOKENS <= 444:
    raise RuntimeError("WHISPER_MAX_NEW_TOKENS must be 1..444")


class Failure(Exception):
    """An error answer: {"error": {"code", "message"}}."""

    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


class State:
    """The loaded model."""

    model = None
    error = ""
    version = ""
    slots: asyncio.Semaphore


state = State()


def pkg(name: str) -> str:
    try:
        return package_version(name)
    except PackageNotFoundError:
        return "unknown"


def load():
    """Loads the weights once; never per request."""

    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model

    try:
        path = MODEL
        revision = ""
        if not os.path.isdir(path):
            # the snapshot folder of the Hugging Face cache is named by the commit of the weights
            path = download_model(MODEL, local_files_only=OFFLINE)
            revision = os.path.basename(os.path.normpath(path))[:12]

        model = WhisperModel(path, device=DEVICE, compute_type=COMPUTE, cpu_threads=THREADS,
                             num_workers=MAX_JOBS, local_files_only=True)
        version = f"faster-whisper {pkg('faster-whisper')}, ctranslate2 {pkg('ctranslate2')}"
        if revision:
            version += f", weights {revision}"
        state.version, state.error = version, ""
        state.model = model  # last: /readyz answers ready from here on
        log.info("model %s loaded (%s, %s)", MODEL, DEVICE, COMPUTE)
    except Exception as exc:  # reported by /readyz
        state.error = f"{type(exc).__name__}: {exc}"[:300]
        log.error("model %s not loaded: %s", MODEL, state.error)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.slots = asyncio.Semaphore(MAX_JOBS)
    threading.Thread(target=load, name="load", daemon=True).start()
    yield
    state.model = None


app = FastAPI(title="AIR whisper", version="2.0.0", lifespan=lifespan)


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


@app.get("/healthz")
async def health():
    return {"status": "ok"}


@app.get("/readyz")
async def ready():
    if state.model is None:
        if state.error:
            raise Failure(503, "model_unavailable", state.error)
        raise Failure(503, "not_ready", "model is loading")
    return {"status": "ready", "model": MODEL, "version": state.version, "device": DEVICE, "compute_type": COMPUTE}


def authenticate(request: Request):
    if API_KEY and not hmac.compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {API_KEY}".encode()
    ):
        raise Failure(401, "unauthorized", "invalid API key", {"WWW-Authenticate": "Bearer"})


def decode(path: str) -> np.ndarray:
    """16 kHz mono float32 of a local file. Only ordinary demuxers, a time limit, no network."""

    command = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
               "-format_whitelist", "mp3,wav,flac,ogg,mov,aac,matroska,webm,aiff,asf,ac3,amr,caf",
               "-i", path, "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(RATE),
               "-t", str(MAX_SECONDS + 1), "-f", "s16le", "pipe:1"]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=DECODE_TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise Failure(422, "invalid_audio", "audio decoding timed out")
    if result.returncode or not result.stdout:
        raise Failure(422, "invalid_audio", "unsupported, invalid or empty audio")
    if len(result.stdout) > MAX_SECONDS * RATE * 2:
        raise Failure(413, "too_long", f"audio is longer than {MAX_SECONDS} s")
    return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.0


def fin(value, digits: int):
    """A rounded finite number or None."""

    if value is None:
        return None
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def segment(s, words: bool) -> dict:
    """One whisper segment as a dict. avg_logprob, no_speech_prob and
    compression_ratio are those of the decoded 30 s window it came from."""

    item = {
        "id": s.id, "start": fin(s.start, 3), "end": fin(s.end, 3), "text": guard.clean(s.text),
        "avg_logprob": fin(s.avg_logprob, 4), "no_speech_prob": fin(s.no_speech_prob, 4),
        "compression_ratio": fin(s.compression_ratio, 3), "temperature": fin(s.temperature, 2),
        "word_probability": None,
    }
    if words:
        item["words"] = [{"word": w.word.strip(), "start": fin(w.start, 3), "end": fin(w.end, 3),
                          "probability": fin(w.probability, 4)} for w in (s.words or [])
                         if any(c.isalnum() for c in w.word)]
        probs = [w["probability"] for w in item["words"] if w["probability"] is not None]
        if probs:
            item["word_probability"] = round(sum(probs) / len(probs), 4)
    item["confidence"] = fin(guard.segment_confidence(item), 4)
    return item


def detect(model, audio: np.ndarray, count: int = LANGUAGE_SEGMENTS, floor_db: float | None = None,
           cancel: threading.Event | None = None) -> tuple[str | None, float | None, list[dict], list[dict]]:
    """The language over the loudest 30 s windows of the whole track, the
    probabilities averaged. Whisper itself looks at the start only: the
    intro of a song has no words, and over the near silent start of a
    vocals stem large-v3-turbo said "en 0.73" for a Russian song and then
    printed an English translation instead of the lyrics.

    With floor_db the windows quieter than it (dBFS, RMS of the window) are
    not listened to: the gaps of a vocals stem. Answers the language, its
    mean probability, the best candidates and the windows; no language
    when no window is left."""

    size = 30 * RATE
    windows = [(i, audio[i:i + size]) for i in range(0, len(audio), size)]
    windows = [w for w in windows if len(w[1]) >= 5 * RATE] or [(0, audio)]
    power = {start: float(np.mean(np.square(w, dtype=np.float64))) for start, w in windows}
    if floor_db is not None:
        windows = [w for w in windows if power[w[0]] > 10 ** (floor_db / 10)]
    windows.sort(key=lambda w: power[w[0]], reverse=True)
    windows = windows[:count]
    if not windows:
        return None, None, [], []

    total: dict[str, float] = {}
    used = []
    for start, w in windows:
        if cancel is not None and cancel.is_set():
            raise Failure(499, "cancelled", "client disconnected")
        _, _, probs = model.detect_language(audio=w)
        best = max(probs, key=lambda item: item[1])
        used.append({"start": round(start / RATE, 3), "end": round((start + len(w)) / RATE, 3),
                     "language": best[0], "probability": fin(best[1], 4)})
        for code, p in probs:
            total[code] = total.get(code, 0.0) + float(p)

    ranked = sorted(total.items(), key=lambda item: item[1], reverse=True)
    candidates = [{"language": code, "probability": round(p / len(windows), 4)} for code, p in ranked[:5]]
    return ranked[0][0], ranked[0][1] / len(windows), candidates, used


def identify(model, path, count, cancel: threading.Event) -> dict:
    """Decodes the file and detects the language of its vocals: no
    transcription. Whisper names a language for any sound, so the answer is
    claimed only when the mean probability over the windows reaches
    WHISPER_LANGUAGE_MIN_PROB."""

    audio = decode(path)
    duration = len(audio) / RATE
    if duration < MIN_SECONDS:
        raise Failure(422, "too_short", f"audio is shorter than {MIN_SECONDS:g} s")

    result = {
        "model": MODEL, "version": state.version, "device": DEVICE, "compute_type": COMPUTE,
        "available": False, "language": None, "language_probability": None, "languages": [], "windows": [],
        "duration": round(duration, 3), "signal_seconds": None, "warnings": [],
    }

    if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
        result["warnings"].append("the audio is silent")
        return result

    regions = guard.active(audio, RATE, ENERGY_GATE_DB)
    covered = sum(e - s for s, e in regions)
    if not regions:
        result["warnings"].append("no signal above the energy gate")
        return result
    if covered < 0.95 * duration:
        result["signal_seconds"] = round(covered, 3)

    if not model.model.is_multilingual:
        result.update({"available": True, "language": "en"})
        result["warnings"].append("the model knows English only: the language was not detected")
        return result

    code, probability, candidates, windows = detect(model, audio, count, ENERGY_GATE_DB, cancel)
    result["languages"], result["windows"] = candidates, windows
    if code is None:
        result["warnings"].append("no signal above the energy gate")
        return result
    if probability < LANGUAGE_MIN_PROB:
        result["warnings"].append("the language detection is not confident")
        return result

    result.update({"available": True, "language": code, "language_probability": fin(probability, 4)})
    return result


def infer(model, path, task, language, words, vad, beam, guarded, cancel: threading.Event) -> dict:
    """Decodes the file and transcribes it."""

    audio = decode(path)
    duration = len(audio) / RATE
    if duration < MIN_SECONDS:
        raise Failure(422, "too_short", f"audio is shorter than {MIN_SECONDS:g} s")
    if task == "translate" and (MODEL in ("turbo", "large-v3-turbo") or MODEL.startswith("distil-")):
        raise Failure(422, "bad_request", "this model does not translate")
    given = language is not None
    if not given and not model.model.is_multilingual:
        language, given = "en", True

    result = {
        "model": MODEL, "version": state.version, "device": DEVICE, "compute_type": COMPUTE, "task": task,
        "available": False, "language": None, "language_probability": None, "languages": [],
        "duration": round(duration, 3), "speech_seconds": None, "signal_seconds": None, "vocal_seconds": 0.0,
        "text": "", "confidence": None, "avg_logprob": None, "no_speech_prob": None, "compression_ratio": None,
        "word_probability": None, "low_confidence_words": None, "word_count": 0,
        "segments": [], "dropped": [], "warnings": [],
    }

    if float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS:
        result["warnings"].append("the audio is silent")
        return result

    # Parts without signal are not decoded: nothing for a mix, most of a
    # vocals stem of a track with few or no vocals.
    clips = "0"
    if not vad:
        regions = guard.active(audio, RATE, ENERGY_GATE_DB)
        covered = sum(e - s for s, e in regions)
        if not regions:
            result["warnings"].append("no signal above the energy gate")
            return result
        if covered < 0.95 * duration:
            clips = [t for region in regions for t in region]
            result["signal_seconds"] = round(covered, 3)

    # No previous-text conditioning: one bad window must not poison the next
    # ones (loops). VAD is off by default: Silero VAD is a speech detector and
    # cuts most singing over a mix.
    probability, candidates = None, []
    if not given:
        language, probability, candidates, _ = detect(model, audio)

    segments, info = model.transcribe(
        audio, task=task, language=language, beam_size=beam, word_timestamps=words,
        vad_filter=vad, condition_on_previous_text=False,
        clip_timestamps=clips,
        temperature=TEMPERATURES, max_new_tokens=MAX_NEW_TOKENS,
    )

    raw = []
    for s in segments:  # decoding happens lazily here
        if cancel.is_set():
            raise Failure(499, "cancelled", "client disconnected")
        raw.append(segment(s, words))

    if guarded:
        kept, dropped = guard.apply(raw, LIMITS)
    else:
        kept, dropped = [s for s in raw if s["text"]], []

    if guarded and guard.sparse(kept, duration, LIMITS):
        dropped = sorted(dropped + [{**s, "reason": "sparse"} for s in kept], key=lambda s: s["start"])
        kept = []

    for s in kept + dropped:
        s.pop("word_probability", None)
    for s in dropped:
        s.pop("words", None)
        s.pop("id", None)
        s.pop("confidence", None)
        s.pop("temperature", None)

    if vad:
        result["speech_seconds"] = fin(info.duration_after_vad, 3)

    # candidates of the detection, kept even when nothing was recognized
    result["languages"] = candidates

    result["segments"], result["dropped"] = kept, dropped
    if not kept:
        return result  # no lyrics: the detected language of music without words means nothing

    stats = guard.summary(kept)
    result.update({
        "available": True,
        "language": language,
        "language_probability": fin(probability, 4),
        "text": "\n".join(s["text"] for s in kept),
        "vocal_seconds": round(stats["vocal_seconds"], 3),
        "confidence": fin(stats["confidence"], 4),
        "avg_logprob": fin(stats["avg_logprob"], 4),
        "no_speech_prob": fin(stats["no_speech_prob"], 4),
        "compression_ratio": fin(stats["compression_ratio"], 3),
        "word_probability": fin(stats["word_probability"], 4),
        "low_confidence_words": fin(stats["low_confidence_words"], 4),
        "word_count": stats["word_count"],
    })
    if probability is not None and probability < 0.5:
        result["warnings"].append("the language detection is not confident")
    return result


async def watch(request: Request, cancel: threading.Event):
    """Sets cancel when the client goes away, so the decoding stops."""

    while not cancel.is_set():
        if await request.is_disconnected():
            cancel.set()
            return
        await asyncio.sleep(1)


@app.post("/v1/transcribe")
async def transcribe(
    request: Request,
    task: Literal["transcribe", "translate"] = "transcribe",
    language: Annotated[str | None, Query(pattern=r"^[a-z]{2,3}$")] = None,
    word_timestamps: bool = True,
    vad_filter: bool | None = None,
    guarded: Annotated[bool, Query(alias="guard")] = True,
    beam_size: Annotated[int | None, Query(ge=1, le=10)] = None,
):
    """Raw binary audio body, not multipart; times in seconds."""

    vad = VAD_FILTER if vad_filter is None else vad_filter
    return await serve(request, lambda model, path, cancel: infer(
        model, path, task, language, word_timestamps, vad, beam_size or BEAM_SIZE, guarded, cancel))


@app.post("/v1/language")
async def detect_language(
    request: Request,
    segments: Annotated[int | None, Query(ge=1, le=12)] = None,
):
    """Raw binary audio body, not multipart. The language of the vocals from
    up to `segments` of the loudest 30 s windows, without a transcription."""

    count = segments or LANGUAGE_WINDOWS
    return await serve(request, lambda model, path, cancel: identify(model, path, count, cancel))


async def serve(request: Request, work) -> dict:
    """Receives the raw body into a temporary file and runs
    work(model, path, cancel) in an inference slot."""

    authenticate(request)
    if state.model is None:
        await ready()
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

    slots = state.slots
    if slots.locked():
        raise Failure(429, "busy", "all inference slots are busy", {"Retry-After": "5"})
    await slots.acquire()

    started = time.monotonic()
    cancel = threading.Event()
    watcher = None
    try:
        with tempfile.TemporaryDirectory(prefix="whisper-") as directory:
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

            watcher = asyncio.create_task(watch(request, cancel))
            try:
                result = await run_in_threadpool(work, state.model, path, cancel)
            except Failure:
                raise
            except ValueError as exc:
                raise Failure(422, "bad_request", f"invalid language or options: {exc}"[:200])
            except Exception as exc:
                log.error("inference failed: %s", type(exc).__name__)
                raise Failure(500, "internal", "inference failed")

            result["processing_ms"] = round((time.monotonic() - started) * 1000)
            return result
    except ClientDisconnect:
        raise Failure(400, "cancelled", "client disconnected")
    finally:
        cancel.set()
        if watcher is not None:
            watcher.cancel()
        slots.release()

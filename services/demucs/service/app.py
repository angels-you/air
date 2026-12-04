"""Demucs source separation service.

POST /v1/separate takes one audio file (raw body) and answers a ZIP with
vocals, drums, bass, other and instrumental (drums + bass + other) plus
manifest.json: the settings and the measured stem features (relative
energy of every stem, levels, vocal presence, vocal segments).

Memory stays bounded for any track length: the decoded mix and the stems
live in files of the request folder and the model runs over blocks of
DEMUCS_BLOCK_SECONDS that are cross-faded. The request folder is removed
when the answer is sent or the request fails; nothing else is kept.
"""

import asyncio
import hmac
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from importlib import metadata
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model
from fastapi import FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

log = logging.getLogger("uvicorn.error")

MODELS = {"htdemucs", "htdemucs_ft", "hdemucs_mmi", "mdx", "mdx_extra"}
STEMS = ("vocals", "drums", "bass", "other")

MODEL = os.getenv("DEMUCS_MODEL", "htdemucs")
DEVICE = os.getenv("DEMUCS_DEVICE", "cpu")
THREADS = int(os.getenv("DEMUCS_THREADS", "4"))
SHIFTS = int(os.getenv("DEMUCS_SHIFTS", "0"))
OVERLAP = float(os.getenv("DEMUCS_OVERLAP", "0.25"))
BLOCK_SECONDS = float(os.getenv("DEMUCS_BLOCK_SECONDS", "60"))
MAX_BYTES = int(os.getenv("DEMUCS_MAX_UPLOAD_MB", "512")) * 1024**2
MAX_SECONDS = int(os.getenv("DEMUCS_MAX_SECONDS", "1800"))
DECODE_TIMEOUT = int(os.getenv("DEMUCS_DECODE_TIMEOUT", "120"))
QUEUE_SECONDS = float(os.getenv("DEMUCS_QUEUE_SECONDS", "300"))
TOKEN = os.getenv("DEMUCS_API_KEY", "")
WORK = Path(os.getenv("DEMUCS_WORK_DIR", "/work"))

# No playlist or manifest demuxers and no network protocols.
DEMUXERS = "mp3,wav,flac,ogg,mov,matroska,webm,aac,aiff,asf,ape,wv,alac"

FADE_SECONDS = 2.0  # cross-fade between two blocks
TAIL_SECONDS = 15.0  # a shorter rest joins the last block
MIN_SECONDS = 1.0

# Vocal activity: a window of the vocals stem is active when its RMS is
# above VOCAL_FLOOR_DBFS and not more than VOCAL_BELOW_MIX_DB under the
# RMS of the mix in the same window (the second rule drops the bleed
# every separator leaves in the vocals stem of an instrumental track).
WINDOW_SECONDS = 0.1
ACTIVE_FLOOR_DBFS = -50.0  # any stem: audible in the window
VOCAL_FLOOR_DBFS = -40.0
VOCAL_BELOW_MIX_DB = 15.0
VOCAL_SMOOTH_SECONDS = 0.5  # median filter over the window flags
VOCAL_JOIN_SECONDS = 1.0  # shorter gaps inside a vocal segment are closed
VOCAL_MIN_SECONDS = 1.0  # shorter vocal segments are dropped
VOCALS_MIN_PRESENCE = 0.05  # vocals_detected needs this share of the time
MAX_SEGMENTS = 100  # AIR keeps at most 100 items of a list


class Failure(Exception):
    """An error answer: http status, stable code and a short message."""

    def __init__(self, status, code, message, headers=None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


class Cancelled(Exception):
    """The client went away."""


def version(package):
    """Installed version of a package or an empty string."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return ""


def load():
    """Load the model once; fails fast on a wrong configuration."""
    if MODEL not in MODELS or DEVICE not in {"cpu", "cuda", "auto"}:
        raise RuntimeError("Unsupported DEMUCS_MODEL or DEMUCS_DEVICE")
    if min(THREADS, MAX_BYTES, MAX_SECONDS, DECODE_TIMEOUT) <= 0 or BLOCK_SECONDS < 20:
        raise RuntimeError("Limits must be positive and DEMUCS_BLOCK_SECONDS at least 20")
    if not 0 <= SHIFTS <= 5 or not 0 <= OVERLAP <= 0.75 or QUEUE_SECONDS < 0:
        raise RuntimeError("DEMUCS_SHIFTS must be 0..5, DEMUCS_OVERLAP 0..0.75")

    device = "cuda" if DEVICE == "auto" and torch.cuda.is_available() else ("cpu" if DEVICE == "auto" else DEVICE)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)

    model = get_model(MODEL).eval()
    missing = [s for s in STEMS if s not in model.sources]
    if missing:
        raise RuntimeError(f"Model {MODEL} has no {missing} source")

    # apply_model moves a single model or every member of a bag to the device.
    return model, device


@asynccontextmanager
async def lifespan(app):
    WORK.mkdir(parents=True, exist_ok=True)

    # The work folder belongs to this single worker: drop what a crash left.
    for p in WORK.glob("job-*"):
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)

    app.state.model, app.state.device = await run_in_threadpool(load)
    app.state.slot = asyncio.Semaphore(1)
    yield


app = FastAPI(title="Demucs local separation", version="2.0.0", lifespan=lifespan)


@app.exception_handler(Failure)
async def on_failure(request, exc):
    return JSONResponse({"code": exc.code, "message": exc.message}, status_code=exc.status, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def on_invalid(request, exc):
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(x) for x in first.get("loc", []))
    return JSONResponse({"code": "invalid_request", "message": f"{where}: {first.get('msg', 'invalid')}"}, status_code=422)


def authorize(request):
    """Bearer token check when DEMUCS_API_KEY is set."""
    given = request.headers.get("authorization", "").encode()
    if TOKEN and not hmac.compare_digest(given, ("Bearer " + TOKEN).encode()):
        raise Failure(401, "unauthorized", "Unauthorized", {"WWW-Authenticate": "Bearer"})


def describe(state):
    """The loaded model, for /readyz, /v1/models and the manifest."""
    model = state.model
    return {
        "model": MODEL,
        "device": state.device,
        "version": "demucs " + version("demucs"),
        "torch": version("torch"),
        "sources": list(model.sources),
        "sample_rate": int(model.samplerate),
        "channels": int(model.audio_channels),
    }


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/readyz")
def ready():
    # The app only serves after the lifespan loaded the model.
    return {"status": "ready", **describe(app.state)}


@app.get("/v1/models")
def models(request: Request):
    authorize(request)
    return {"active": MODEL, "available": sorted(MODELS), **describe(app.state),
            "defaults": {"shifts": SHIFTS, "overlap": OVERLAP, "block_seconds": BLOCK_SECONDS},
            "limits": {"max_seconds": MAX_SECONDS, "max_upload_bytes": MAX_BYTES}}


def decode(directory, rate, channels):
    """Decode the upload with ffmpeg to raw float32; returns the file and its frames."""
    raw = directory / "mix.f32"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file,pipe",
           "-format_whitelist", DEMUXERS, "-i", str(directory / "input.audio"),
           "-map", "0:a:0", "-vn", "-sn", "-dn", "-t", str(MAX_SECONDS + 1),
           "-ar", str(rate), "-ac", str(channels),
           "-c:a", "pcm_f32le", "-f", "f32le", str(raw)]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=DECODE_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise Failure(422, "invalid_audio", "Audio decoding timed out")
    if proc.returncode or not raw.exists() or raw.stat().st_size == 0:
        raise Failure(422, "invalid_audio", "Unsupported or invalid audio")

    (directory / "input.audio").unlink()

    frames = raw.stat().st_size // (4 * channels)
    if frames > MAX_SECONDS * rate:
        raise Failure(413, "too_long", f"Audio is longer than {MAX_SECONDS} s")
    if frames < MIN_SECONDS * rate:
        raise Failure(422, "too_short", f"Audio is shorter than {MIN_SECONDS} s")

    return raw, frames


def read(path, channels, start, count):
    """Frames [start, start+count) of a raw float32 file as (frames, channels)."""
    data = np.fromfile(path, dtype="<f4", count=count * channels, offset=start * channels * 4)
    return data.reshape(-1, channels)


def chunks(frames, size):
    """(start, count) pairs that cover frames."""
    for start in range(0, frames, size):
        yield start, min(size, frames - start)


def blocks(frames, block, fade, tail):
    """(start, end) of the cross-faded blocks: every block starts fade
    frames before the end of the previous one; a rest shorter than tail
    joins the last block."""
    out, start = [], 0
    while True:
        end = start + block
        if frames - end < tail:
            out.append((start, frames))
            return out

        out.append((start, end))
        start = end - fade


def measure(raw, frames, channels):
    """Mean and deviation of the mono mix (the demucs normalisation) and its peak."""
    total = squares = peak = 0.0
    for start, count in chunks(frames, 1 << 20):
        x = read(raw, channels, start, count)
        if not np.isfinite(x).all():
            raise Failure(422, "invalid_audio", "Audio contains non-finite samples")

        ref = x.mean(axis=1, dtype=np.float64)
        total += float(ref.sum())
        squares += float(np.square(ref).sum())
        peak = max(peak, float(np.abs(x).max()))

    mean = total / frames
    return mean, math.sqrt(max(squares / frames - mean * mean, 0.0)), peak


def infer(directory, raw, frames, model, device, shifts, overlap, segment, cancel):
    """Run the model block by block; writes one raw float32 file per stem."""
    rate, channels = int(model.samplerate), int(model.audio_channels)
    paths = {name: directory / f"{name}.f32" for name in STEMS}
    index = [model.sources.index(name) for name in STEMS]

    mean, std, peak = measure(raw, frames, channels)
    if peak == 0 or std < 1e-8:
        # digital silence: nothing to separate
        zeros = np.zeros((min(frames, 1 << 20), channels), dtype="<f4")
        for path in paths.values():
            with path.open("wb") as f:
                for _, count in chunks(frames, 1 << 20):
                    f.write(zeros[:count].tobytes())
        return paths

    fade = int(FADE_SECONDS * rate)
    up = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)[:, None]
    files = [paths[name].open("wb") for name in STEMS]
    carry = None  # the faded-out end of the previous block, per stem

    try:
        for start, end in blocks(frames, int(BLOCK_SECONDS * rate), fade, int(TAIL_SECONDS * rate)):
            if cancel.is_set():
                raise Cancelled()

            x = torch.from_numpy((read(raw, channels, start, end - start).T - mean) / std).float()
            with torch.inference_mode():
                out = apply_model(model, x[None], device=device, shifts=shifts, split=True,
                                  overlap=overlap, segment=segment, num_workers=0, progress=False)[0]
            out = (out.cpu().numpy() * std + mean).astype(np.float32)  # (sources, channels, frames)
            if not np.isfinite(out).all():
                raise Failure(500, "internal", "Separation produced invalid samples")

            last = end == frames
            keep = []
            for n, (i, f) in enumerate(zip(index, files)):
                y = out[i].T  # (frames, channels)
                if carry is not None:
                    y[:fade] = y[:fade] * up + carry[n]
                if last:
                    f.write(y.tobytes())
                else:
                    f.write(y[:-fade].tobytes())
                    keep.append(y[-fade:] * (1.0 - up))
            carry = keep
    finally:
        for f in files:
            f.close()

    return paths


def db(value):
    """Amplitude as dBFS, None for silence (under -120 dBFS: rounding noise)."""
    return round(20.0 * math.log10(value), 2) if value > 1e-6 else None


def ratio_db(a, b):
    """Energy ratio a/b in dB, None when one side is silent."""
    return round(10.0 * math.log10(a / b), 2) if a > 1e-12 and b > 1e-12 else None


def window_db(rms):
    """Window RMS values as dBFS (-inf for silence)."""
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(rms)


def median(flags, width):
    """Median filter over boolean flags, width windows (odd)."""
    if width < 3 or flags.size < width:
        return flags

    padded = np.pad(flags.astype(np.int16), width // 2, mode="edge")
    return np.convolve(padded, np.ones(width, dtype=np.int16), mode="valid") > width // 2


def segments(flags, step, total):
    """Runs of active windows as [start, end] seconds: short gaps are
    closed, short runs dropped."""
    out = []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    for a, b in zip(edges[::2], edges[1::2]):
        start, end = a * step, min(b * step, total)
        if out and start - out[-1][1] < VOCAL_JOIN_SECONDS:
            out[-1][1] = end
        else:
            out.append([start, end])

    return [[round(float(a), 2), round(float(b), 2)] for a, b in out if b - a >= VOCAL_MIN_SECONDS]


def analyze(raw, paths, frames, rate, channels):
    """Stem features from the separated signals (before any output gain)."""
    win = int(WINDOW_SECONDS * rate)
    names = list(STEMS) + ["instrumental", "mix"]
    energy = dict.fromkeys(names, 0.0)
    peak = dict.fromkeys(names, 0.0)
    rms = {name: [] for name in names}

    for start, count in chunks(frames, win * 100):
        data = {name: read(paths[name], channels, start, count) for name in STEMS}
        data["instrumental"] = data["drums"] + data["bass"] + data["other"]
        data["mix"] = read(raw, channels, start, count)

        for name, x in data.items():
            square = np.square(x, dtype=np.float64).mean(axis=1)
            energy[name] += float(square.sum())
            peak[name] = max(peak[name], float(np.abs(x).max()))

            # the last window may be shorter
            n = math.ceil(count / win)
            sums = np.add.reduceat(square, np.arange(0, count, win))
            sizes = np.minimum(win, count - np.arange(n) * win)
            rms[name].append(np.sqrt(sums / sizes))

    seconds = frames / rate
    rms = {name: np.concatenate(v) for name, v in rms.items()}
    level = {name: window_db(v) for name, v in rms.items()}
    total = sum(energy[name] for name in STEMS)

    features = {}
    for name in STEMS:
        features[f"{name}_energy_ratio"] = round(energy[name] / total, 4) if total > 0 else None
    for name in list(STEMS) + ["instrumental"]:
        features[f"{name}_rms_dbfs"] = db(math.sqrt(energy[name] / frames))
        features[f"{name}_peak_dbfs"] = db(peak[name])
    for name in ("drums", "bass", "other"):
        features[f"{name}_active_ratio"] = round(float(np.mean(level[name] > ACTIVE_FLOOR_DBFS)), 4)

    active = (level["vocals"] > VOCAL_FLOOR_DBFS) & (level["vocals"] > level["mix"] - VOCAL_BELOW_MIX_DB)
    width = int(round(VOCAL_SMOOTH_SECONDS / WINDOW_SECONDS)) | 1
    parts = segments(median(active, width), win / rate, seconds)
    sung = sum(b - a for a, b in parts)
    audible = float(np.mean(level["mix"] > ACTIVE_FLOOR_DBFS))

    features["vocals_to_instrumental_db"] = ratio_db(energy["vocals"], energy["instrumental"])
    features["vocal_presence"] = round(sung / seconds, 4)
    features["vocal_presence_audible"] = round(min(1.0, sung / (seconds * audible)), 4) if audible > 0 else None
    features["vocals_active_seconds"] = round(sung, 2)
    features["vocals_first_seconds"] = parts[0][0] if parts else None
    features["vocals_last_seconds"] = parts[-1][1] if parts else None
    features["vocal_segments_count"] = len(parts)
    features["vocals_detected"] = bool(features["vocal_presence"] >= VOCALS_MIN_PRESENCE)

    # level of the vocals stem while it is active: how loud the voice sits in the mix
    mask = np.zeros(level["vocals"].size, dtype=bool)
    for a, b in parts:
        mask[int(round(a * rate / win)):int(round(b * rate / win))] = True
    if mask.any():
        voice = float(np.square(rms["vocals"][mask]).mean())
        under = float(np.square(rms["instrumental"][mask]).mean())
        features["vocals_active_rms_dbfs"] = db(math.sqrt(voice))
        features["vocals_active_to_instrumental_db"] = ratio_db(voice, under)
    else:
        features["vocals_active_rms_dbfs"] = None
        features["vocals_active_to_instrumental_db"] = None

    data = {
        "vocal_segments": [{"start": a, "end": b} for a, b in parts[:MAX_SEGMENTS]],
        "vocal_segments_truncated": len(parts) > MAX_SEGMENTS,
        "thresholds": {
            "window_seconds": WINDOW_SECONDS,
            "active_floor_dbfs": ACTIVE_FLOOR_DBFS,
            "vocal_floor_dbfs": VOCAL_FLOOR_DBFS,
            "vocal_below_mix_db": VOCAL_BELOW_MIX_DB,
            "vocal_smooth_seconds": VOCAL_SMOOTH_SECONDS,
            "vocal_join_seconds": VOCAL_JOIN_SECONDS,
            "vocal_min_seconds": VOCAL_MIN_SECONDS,
            "vocals_min_presence": VOCALS_MIN_PRESENCE,
        },
    }

    return features, data, max(peak[name] for name in list(STEMS) + ["instrumental"])


def export(directory, paths, frames, rate, channels, fmt, bits, gain):
    """Write the stems and the instrumental as audio files; one shared
    gain keeps their relative levels."""
    names = list(STEMS) + ["instrumental"]
    targets = {name: directory / f"{name}.{fmt}" for name in names}
    outs = {name: sf.SoundFile(str(path), "w", samplerate=rate, channels=channels,
                               format=fmt.upper(), subtype=f"PCM_{bits}") for name, path in targets.items()}
    try:
        for start, count in chunks(frames, 1 << 20):
            data = {name: read(paths[name], channels, start, count) for name in STEMS}
            data["instrumental"] = data["drums"] + data["bass"] + data["other"]
            for name in names:
                outs[name].write(data[name] * np.float32(gain))
    finally:
        for f in outs.values():
            f.close()

    for path in paths.values():
        path.unlink()

    return [{"name": name, "file": targets[name].name, "bytes": targets[name].stat().st_size} for name in names]


def separate(directory, model, device, info, fmt, bits, shifts, overlap, segment, cancel):
    """The whole request: decode, separate, measure, pack. Returns the ZIP path."""
    started = time.monotonic()
    rate, channels = int(model.samplerate), int(model.audio_channels)

    raw, frames = decode(directory, rate, channels)
    paths = infer(directory, raw, frames, model, device, shifts, overlap, segment, cancel)
    features, data, peak = analyze(raw, paths, frames, rate, channels)
    raw.unlink()

    gain = min(1.0, 0.999 / peak) if peak > 0 else 1.0
    files = export(directory, paths, frames, rate, channels, fmt, bits, gain)

    manifest = {
        "model": info["model"], "version": info["version"], "torch": info["torch"], "device": device,
        "format": fmt, "bits": bits, "sample_rate": rate, "channels": channels,
        "duration_seconds": round(frames / rate, 3), "gain": round(gain, 6),
        "shifts": shifts, "overlap": overlap, "segment": segment, "block_seconds": BLOCK_SECONDS,
        "processing_seconds": round(time.monotonic() - started, 3),
        "features": features, "data": data, "stems": files,
    }

    archive = directory / "stems.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2, allow_nan=False))
        for entry in files:
            p = directory / entry["file"]
            z.write(p, entry["file"])
            p.unlink()

    return archive


class ArchiveResponse(FileResponse):
    """Sends the ZIP, then removes the request folder and frees the worker."""

    def __init__(self, archive, directory, slot):
        super().__init__(archive, media_type="application/zip", filename="stems.zip",
                         headers={"Cache-Control": "no-store"})
        self.directory, self.slot = directory, slot

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.slot.release()


async def watch(request, cancel):
    """Tell the worker thread when the client disconnects."""
    while not await request.is_disconnected():
        await asyncio.sleep(1)
    cancel.set()


@app.post("/v1/separate", response_class=FileResponse,
          responses={200: {"content": {"application/zip": {}}, "description": "ZIP of the stems and manifest.json"}})
async def endpoint(request: Request,
                   format: Literal["wav", "flac"] = "wav",
                   bits: int = 16,
                   shifts: int | None = Query(None, ge=0, le=5),
                   overlap: float | None = Query(None, ge=0, le=0.75),
                   segment: int | None = Query(None, ge=2, le=7)):
    authorize(request)
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
        raise Failure(415, "invalid_request", "Send raw audio with Content-Type: application/octet-stream")

    if bits not in (16, 24):
        raise Failure(422, "invalid_request", "bits must be 16 or 24")

    length = request.headers.get("content-length")
    if length is not None:
        if not length.isdigit():
            raise Failure(400, "invalid_request", "Invalid Content-Length")
        if int(length) > MAX_BYTES:
            raise Failure(413, "too_large", "Upload too large")

    # one separation at a time: wait DEMUCS_QUEUE_SECONDS for the worker, then busy
    slot = app.state.slot
    try:
        if slot.locked() and QUEUE_SECONDS <= 0:
            raise asyncio.TimeoutError()
        await asyncio.wait_for(slot.acquire(), QUEUE_SECONDS if QUEUE_SECONDS > 0 else None)
    except asyncio.TimeoutError:
        raise Failure(429, "busy", "Worker busy; retry later", {"Retry-After": "10"})

    directory = None
    handed = False
    cancel = threading.Event()
    watcher = None
    try:
        directory = Path(tempfile.mkdtemp(prefix="job-", dir=WORK))
        count = 0
        with (directory / "input.audio").open("wb") as f:
            async for chunk in request.stream():
                count += len(chunk)
                if count > MAX_BYTES:
                    raise Failure(413, "too_large", "Upload too large")
                f.write(chunk)
        if not count:
            raise Failure(400, "invalid_audio", "Empty upload")

        watcher = asyncio.create_task(watch(request, cancel))
        archive = await run_in_threadpool(
            separate, directory, app.state.model, app.state.device, describe(app.state), format, bits,
            SHIFTS if shifts is None else shifts, OVERLAP if overlap is None else overlap, segment, cancel)

        response = ArchiveResponse(archive, directory, slot)
        handed = True
        return response
    except Failure:
        raise
    except Cancelled:
        raise Failure(499, "cancelled", "Client closed the request")
    except Exception:
        log.exception("Separation request failed")
        raise Failure(500, "internal", "Separation failed")
    finally:
        if watcher is not None:
            watcher.cancel()
        if not handed:
            if directory is not None:
                shutil.rmtree(directory, ignore_errors=True)
            slot.release()

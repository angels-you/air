"""AIR benchmark worker. One upload and one HTDemucs pass per track."""
import asyncio
import hashlib
import logging
import math
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from allin1_infer import StemsInput
from allin1_infer.checkpoints import checkpoint_metadata
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

import app as clap
import structure
from speech import main as speech
from spectra import Spectra

log = logging.getLogger("uvicorn.error")
MAX_BYTES = 29_000_000
START = time.monotonic()
CUDA = clap.DEVICE == "cuda"


def checkpoint(item):
    """Fetch only the pinned Harmonix artifacts and verify before loading."""
    dest = Path(os.environ["TORCH_HOME"]) / "hub/checkpoints" / item["name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == item["sha256"]:
        return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(item["url"], timeout=18) as source:
                data = source.read(item["size"] + 1)
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError("invalid Harmonix checkpoint")
            dest.write_bytes(data)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


class Memory:
    """Sample device-wide memory, including the CTranslate2 allocator."""

    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while True:
            free, total = torch.cuda.mem_get_info()
            self.peak = max(self.peak, total - free)
            if self.stop.wait(0.1):
                break

    def __enter__(self):
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
            self.thread.start()
        return self

    def __exit__(self, *_):
        if CUDA:
            self.stop.set()
            self.thread.join()


class Worker:
    """Keep the four models resident and serialize requests per GPU."""

    def __init__(self):
        if not clap.DEVICE == structure.DEVICE == speech.DEVICE:
            raise RuntimeError("model devices must match")
        with ThreadPoolExecutor(max_workers=8) as pool:
            downloads = list(pool.submit(checkpoint, x) for x in checkpoint_metadata(structure.MODEL)["artifacts"])
            self.clap = clap.Engine()
            speech.load()
            if speech.state.model is None:
                raise RuntimeError("Whisper failed to load")
            for download in downloads:
                download.result()
        self.session = structure.load()
        if not structure.state.device.startswith(clap.DEVICE):
            raise RuntimeError("structure device mismatch")
        self.spectra = Spectra(clap.DEVICE)
        self.info = dict(self.clap.info(), bundle="air-four-v2", demucs=structure.DEMUCS,
                         allinone=structure.MODEL, whisper="small", compute=speech.COMPUTE,
                         accelerator=torch.cuda.get_device_name() if CUDA else "cpu",
                         load_ms=round((time.monotonic() - START) * 1000))

    def demix(self, path, work):
        """Share the same four local WAVs between the structure and speech models."""
        folder = self.session._demucs_provider.get_stems(path, work / "stems")
        stems = {name: folder / (name + ".wav") for name in structure.STEMS}
        energy = {}
        for name, stem in stems.items():
            energy[name] = sum(float(np.sum(np.square(block), dtype=np.float64))
                               for block in sf.blocks(stem, blocksize=44100, dtype="float32"))
        total = sum(energy.values())
        return stems, {name: round(value / total, 6) if total else None for name, value in energy.items()}

    def run(self, audio, options):
        start = time.monotonic()
        timings = {}
        with tempfile.TemporaryDirectory(prefix="track-") as tmp, Memory() as memory:
            work = Path(tmp)
            with (work / "input").open("wb") as out:
                shutil.copyfileobj(audio, out)
            path = work / "audio.wav"
            duration = structure.normalize(work / "input", path)
            timings["decode"] = elapsed(start)
            tick = time.monotonic()
            with path.open("rb") as f:
                tags = self.clap.analyze(f, options)
            timings["clap"] = elapsed(tick)
            tick = time.monotonic()
            stems, energy = self.demix(path, work)
            timings["demucs"] = elapsed(tick)
            tick = time.monotonic()
            self.spectra.save(stems, work / "spec")
            timings["spectra"] = elapsed(tick)
            tick = time.monotonic()
            result = self.session.infer(stems_input=StemsInput(**stems, identifier="audio"),
                                        demix_dir=str(work / "demix"), spec_dir=str(work / "spec"),
                                        keep_byproducts=False, multiprocess=False, include_activations=True)
            sections = structure.describe(result, duration)
            timings["allinone"] = elapsed(tick)
            tick = time.monotonic()
            lyrics = speech.infer(speech.state.model, str(stems["vocals"]), "transcribe", None,
                                  False, False, 1, True, threading.Event())
            timings["whisper"] = elapsed(tick)
        return dict(info=self.info, duration=round(duration, 3), elapsed_ms=elapsed(start),
                    timings_ms=timings, peak_device_mib=math.ceil(memory.peak / 2**20),
                    peak_torch_mib=math.ceil(torch.cuda.max_memory_allocated()/2**20) if CUDA else 0,
                    clap=tags, demucs={"model": structure.DEMUCS, "energy_share": energy},
                    allinone=sections, whisper=lyrics)


def elapsed(start):
    return round((time.monotonic() - start) * 1000)


@asynccontextmanager
async def lifespan(app):
    app.state.worker = Worker()
    app.state.lock = asyncio.Lock()
    yield
    app.state.worker.session.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/ping")
@app.get("/healthz")
async def ping():
    return {"status": "ok"}


@app.get("/v1/info")
async def info():
    return app.state.worker.info


@app.post("/v1/analyze")
async def analyze(audio: UploadFile = File(...), options: str = Form("{}")):
    if not audio.size or audio.size > MAX_BYTES:
        raise HTTPException(413, "invalid upload size")
    if app.state.lock.locked():
        raise HTTPException(429, "worker busy")
    try:
        opt = clap.Options.model_validate_json(options)
        if sum(map(len, opt.dictionaries.values())) > clap.MAX_LABELS:
            raise ValueError("too many labels")
    except ValueError:
        raise HTTPException(422, "invalid options") from None
    async with app.state.lock:
        try:
            return await run_in_threadpool(app.state.worker.run, audio.file, opt)
        except (clap.Failure, structure.Fail, speech.Failure) as exc:
            raise HTTPException(exc.status, exc.code) from None

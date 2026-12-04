"""CLAP service: audio embeddings and zero-shot tags of one track.

The model is loaded once at start from CLAP_MODEL_DIR (never downloaded
here). The label dictionaries come with the request; the text embedding
of every prompt is computed once and kept in memory, so only the first
track after a start pays for them.
"""

import asyncio
import hmac
import os
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from transformers import AutoTokenizer, ClapFeatureExtractor, ClapModel

import core

SERVICE_VERSION = '2.0.0'

MODEL_ID = os.getenv('CLAP_MODEL_ID', 'laion/larger_clap_music_and_speech')
REVISION = os.getenv('CLAP_MODEL_REVISION', '195c3a3e68faebb3e2088b9a79e79b43ddbda76b')
MODEL_DIR = os.getenv('CLAP_MODEL_DIR', '/opt/clap-model')
DEVICE = os.getenv('CLAP_DEVICE', 'cpu')
THREADS = int(os.getenv('CLAP_THREADS', '4'))
BATCH = int(os.getenv('CLAP_BATCH_SIZE', '4'))
MAX_UPLOAD = int(os.getenv('CLAP_MAX_UPLOAD_MB', '400')) * 1024**2
MAX_SECONDS = int(os.getenv('CLAP_MAX_AUDIO_SECONDS', '1800'))
MAX_SEGMENTS = int(os.getenv('CLAP_MAX_SEGMENTS', '256'))
MAX_LABELS = int(os.getenv('CLAP_MAX_LABELS', '2000'))
QUEUE_SECONDS = int(os.getenv('CLAP_QUEUE_SECONDS', '120'))
API_KEY = os.getenv('CLAP_API_KEY', '')
if min(THREADS, BATCH, MAX_UPLOAD, MAX_SECONDS, MAX_SEGMENTS, MAX_LABELS, QUEUE_SECONDS) <= 0:
    raise ValueError('CLAP limits must be positive')

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class Label(BaseModel):
    label: Name
    prompt: Text


class Options(BaseModel):
    """The options part of an audio request."""
    segment_seconds: float = Field(10.0, ge=1.0, le=60.0)
    segment_overlap: float = Field(2.0, ge=0.0, le=59.0)
    include_segments: bool = False
    top: int = Field(10, ge=1, le=100)
    dictionaries: dict[Name, list[Label]] = Field(default_factory=dict)


class TextInput(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=256)


class Failure(Exception):
    """An error answer: {"error": {"code", "message"}}."""

    def __init__(self, status, code, message, headers=None):
        self.status, self.code, self.message, self.headers = status, code, message, headers


class Engine:
    """The loaded model and the cache of text embeddings."""

    def __init__(self):
        torch.set_num_threads(THREADS)
        if DEVICE not in ('cpu', 'cuda'):
            raise ValueError('CLAP_DEVICE must be cpu or cuda')
        if DEVICE == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')

        self.device = torch.device(DEVICE)
        self.extractor = ClapFeatureExtractor.from_pretrained(MODEL_DIR, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = ClapModel.from_pretrained(MODEL_DIR, local_files_only=True).to(self.device).eval()
        self.dim = int(self.model.config.projection_dim)

        # the windows below are cut for a 48 kHz, 10 second, non-fusion model
        if self.extractor.sampling_rate != core.RATE or self.extractor.max_length_s != core.WINDOW_SECONDS or self.model.config.audio_config.enable_fusion:
            raise ValueError('expected a 48 kHz / 10 second non-fusion CLAP model')

        self.cache = {}  # prompt -> unit text vector
        self.lock = threading.Lock()

        # a checkpoint without trained weights answers every text with the
        # same vector (laion/larger_clap_music on the Hub is such a file)
        probe = self.embed_text(['heavy metal music with distorted guitars', 'a quiet solo piano lullaby'])
        if float(probe[0] @ probe[1]) > 0.95:
            raise ValueError(f'{MODEL_ID} does not tell different texts apart: the weights are not trained')

    def info(self):
        return {
            'service_version': SERVICE_VERSION, 'model': MODEL_ID, 'revision': REVISION, 'dimensions': self.dim,
            'device': DEVICE, 'sample_rate': core.RATE, 'window_seconds': core.WINDOW_SECONDS,
            'cached_prompts': len(self.cache),
        }

    @torch.inference_mode()
    def embed_text(self, texts):
        """Unit text vectors, straight from the model."""
        out = []
        for i in range(0, len(texts), 32):
            data = self.tokenizer(texts[i:i + 32], padding=True, truncation=True, max_length=77, return_tensors='pt').to(self.device)
            out.append(features(self.model.get_text_features(**data)))

        vectors = core.unit(np.concatenate(out, axis=0))
        if not np.isfinite(vectors).all():
            raise Failure(500, 'internal', 'invalid text embedding')

        return vectors

    def text(self, prompts):
        """Unit text vectors of the prompts; every prompt is embedded once."""
        with self.lock:
            missing = [p for p in dict.fromkeys(prompts) if p not in self.cache]
            if missing:
                if len(self.cache) + len(missing) > 20 * MAX_LABELS:
                    self.cache.clear()
                for p, v in zip(missing, self.embed_text(missing)):
                    self.cache[p] = v

            return np.stack([self.cache[p] for p in prompts])

    @torch.inference_mode()
    def embed_audio(self, samples, bounds):
        """One vector per window; a short window is repeat padded to 10 s."""
        out = []
        for i in range(0, len(bounds), BATCH):
            clips = [samples[s:e] for s, e in bounds[i:i + BATCH]]
            data = self.extractor(clips, sampling_rate=core.RATE, return_tensors='pt', padding='repeatpad', truncation='rand_trunc').to(self.device)
            out.append(features(self.model.get_audio_features(**data)))

        return np.concatenate(out, axis=0)

    def analyze(self, file, o: Options):
        """Embed a track and rank the labels of every dictionary."""
        started = time.monotonic()
        warnings = []

        segment = o.segment_seconds
        if segment > core.WINDOW_SECONDS:
            warnings.append(f'segment_seconds capped to {core.WINDOW_SECONDS:g}: the window of the model')
            segment = core.WINDOW_SECONDS
        if o.segment_overlap >= segment:
            raise Failure(422, 'invalid_options', 'segment_overlap must be smaller than segment_seconds')

        samples = decode(file)
        planned = core.windows(len(samples), segment, o.segment_overlap, 10**9)
        bounds = core.windows(len(samples), segment, o.segment_overlap, MAX_SEGMENTS)
        if len(bounds) < len(planned):
            warnings.append(f'{len(planned)} windows reduced to {len(bounds)} evenly spaced ones (CLAP_MAX_SEGMENTS)')

        raw = self.embed_audio(samples, bounds)
        try:
            track, keep = core.pool(raw)
        except ValueError as e:
            raise Failure(500, 'internal', str(e)) from None
        if len(keep) < len(bounds):
            warnings.append(f'{len(bounds) - len(keep)} invalid segment embeddings skipped')

        vectors = core.unit(raw)[keep]
        bounds = [bounds[i] for i in keep]

        result = {
            **self.info(),
            'duration_seconds': round(len(samples) / core.RATE, 3),
            'segment_seconds': segment,
            'segment_overlap': o.segment_overlap,
            'segments_used': len(bounds),
            'normalized': True,
            'aggregation': 'mean_pooling',
            'embedding': track.astype(np.float32).tolist(),
            'cohesion': core.cohesion(track, vectors),
            'segments': [],
        }

        for (start, end), vec in zip(bounds, vectors):
            item = {'start': round(start / core.RATE, 3), 'end': round(end / core.RATE, 3)}
            if o.include_segments:
                item['embedding'] = vec.astype(np.float32).tolist()
            result['segments'].append(item)

        if o.dictionaries:
            result['score_type'] = core.SCORE_TYPE
            result['tags'] = {}
            for name, labels in o.dictionaries.items():
                if not labels:
                    continue
                text = self.text([x.prompt for x in labels])
                result['tags'][name] = core.rank([x.label for x in labels], text, track, vectors, o.top)

        result['cached_prompts'] = len(self.cache)
        result['warnings'] = warnings
        result['elapsed_ms'] = int((time.monotonic() - started) * 1000)
        return result


def features(out):
    """The projected embedding as numpy; newer transformers return an output object."""
    if not isinstance(out, torch.Tensor):
        out = out.pooler_output
    return out.float().cpu().numpy()


def decode(file):
    """Decode an uploaded file to 48 kHz mono float samples with ffmpeg."""
    args = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-threads', '1',
            '-protocol_whitelist', 'pipe,fd,file', '-i', 'pipe:0', '-map', '0:a:0', '-vn', '-sn', '-dn',
            '-t', str(MAX_SECONDS + 1), '-ac', '1', '-ar', str(core.RATE), '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1']
    file.seek(0)
    try:
        proc = subprocess.run(args, stdin=file, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=300, check=True)
    except subprocess.TimeoutExpired:
        raise Failure(422, 'invalid_audio', 'audio decoding timed out') from None
    except subprocess.CalledProcessError:
        raise Failure(422, 'invalid_audio', 'invalid or unsupported audio') from None

    samples = np.frombuffer(proc.stdout, dtype='<f4')
    if len(samples) > MAX_SECONDS * core.RATE:
        raise Failure(413, 'too_long', f'audio is longer than {MAX_SECONDS} seconds')
    if len(samples) < core.RATE:
        raise Failure(422, 'too_short', 'audio is shorter than 1 second')
    if not np.isfinite(samples).all():
        raise Failure(422, 'invalid_audio', 'audio has invalid samples')

    return np.clip(samples, -1, 1)


@asynccontextmanager
async def lifespan(app):
    app.state.engine = await run_in_threadpool(Engine)
    app.state.slot = asyncio.Semaphore(1)
    yield


app = FastAPI(title='CLAP audio embeddings and zero-shot tags', version=SERVICE_VERSION, lifespan=lifespan)


@app.exception_handler(Failure)
async def failure(request: Request, e: Failure):
    return JSONResponse({'error': {'code': e.code, 'message': e.message}}, status_code=e.status, headers=e.headers)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, e: RequestValidationError):
    text = '; '.join('.'.join(str(p) for p in x['loc']) + ': ' + x['msg'] for x in e.errors()[:5])
    return JSONResponse({'error': {'code': 'invalid_request', 'message': text}}, status_code=422)


@app.exception_handler(HTTPException)
async def http_failure(request: Request, e: HTTPException):
    return JSONResponse({'error': {'code': 'http_error', 'message': str(e.detail)}}, status_code=e.status_code, headers=e.headers)


async def authorize(request: Request):
    """The optional bearer token of the service."""
    if API_KEY and not hmac.compare_digest(request.headers.get('authorization', '').encode(), ('Bearer ' + API_KEY).encode()):
        raise Failure(401, 'unauthorized', 'unauthorized')


@asynccontextmanager
async def slot(request):
    """One inference at a time; the others wait in line, then get 429."""
    try:
        await asyncio.wait_for(request.app.state.slot.acquire(), timeout=QUEUE_SECONDS)
    except TimeoutError:
        raise Failure(429, 'busy', 'CLAP is busy, retry later', headers={'Retry-After': '10'}) from None
    try:
        yield request.app.state.engine
    finally:
        request.app.state.slot.release()


@app.get('/healthz')
async def health(request: Request):
    """Ready: the route answers only after the model is loaded."""
    return {'status': 'ok', 'model': MODEL_ID, 'revision': REVISION}


@app.get('/v1/info', dependencies=[Depends(authorize)])
async def info(request: Request):
    return request.app.state.engine.info()


@app.post('/v1/embed/text', dependencies=[Depends(authorize)])
async def embed_text(body: TextInput, request: Request):
    """Text vectors of the same space as the audio vectors."""
    async with slot(request) as engine:
        vectors = await run_in_threadpool(engine.text, body.texts)
        return {**engine.info(), 'normalized': True, 'texts': body.texts, 'embeddings': vectors.astype(np.float32).tolist()}


@app.post('/v1/analyze', dependencies=[Depends(authorize)])
async def analyze(request: Request):
    """multipart/form-data: "audio" is the file, "options" the JSON of Options."""
    try:
        size = int(request.headers.get('content-length', ''))
    except ValueError:
        raise Failure(411, 'length_required', 'Content-Length is required') from None
    if size > MAX_UPLOAD:
        raise Failure(413, 'too_large', 'upload exceeds the limit')

    async with slot(request) as engine:
        async with request.form(max_files=1, max_fields=1, max_part_size=4 * 1024**2) as form:
            audio = form.get('audio')
            if not isinstance(audio, UploadFile):
                raise Failure(400, 'invalid_request', 'the "audio" file part is missing')

            try:
                options = Options.model_validate_json(form.get('options') or '{}')
            except (ValidationError, TypeError) as e:
                raise Failure(422, 'invalid_options', error_text(e)) from None
            if sum(len(v) for v in options.dictionaries.values()) > MAX_LABELS:
                raise Failure(422, 'invalid_options', f'more than {MAX_LABELS} labels')

            return await run_in_threadpool(engine.analyze, audio.file, options)


def error_text(e):
    """A short text of a validation error without the input echoed back."""
    if isinstance(e, ValidationError):
        return '; '.join('.'.join(str(p) for p in x['loc']) + ': ' + x['msg'] for x in e.errors()[:5])
    return 'options must be a JSON string'

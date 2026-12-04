"""MERT embedding service: one track in, one track-level vector out.

The track is cut into consecutive windows; every window goes through the
model on its own (bounded memory), its hidden states are mean pooled over
time, the layer choice is applied, and the windows are mean pooled with
the number of frames as the weight.
"""

import asyncio
import hashlib
import hmac
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from .audio import RATE, TooShort, decode, groups, windows

SERVICE_VERSION = '2.0.0'
LOG = logging.getLogger('mert')

MODEL = os.getenv('MERT_MODEL', 'm-a-p/MERT-v1-95M')
REVISION = os.getenv('MERT_REVISION', '12af15fef9d0ac838c3f475bfbbf26d2060dd4f5')
MODEL_DIR = os.getenv('MERT_MODEL_DIR', '/opt/model')
MAX_SECONDS = int(os.getenv('MERT_MAX_SECONDS', '1800'))
MAX_BYTES = int(os.getenv('MERT_MAX_UPLOAD_MB', '200')) * 1024 * 1024
DECODE_TIMEOUT = int(os.getenv('MERT_DECODE_TIMEOUT', '120'))
WINDOW_SECONDS = float(os.getenv('MERT_WINDOW_SECONDS', '5'))
BATCH = max(1, int(os.getenv('MERT_BATCH', '4')))
MAX_SEGMENTS = max(1, int(os.getenv('MERT_MAX_SEGMENTS', '64')))
MAX_QUEUE = max(0, int(os.getenv('MERT_MAX_QUEUE', '2')))
SILENCE_DBFS = float(os.getenv('MERT_SILENCE_DBFS', '-60'))
API_KEY = os.getenv('MERT_API_KEY', '')
TRUST_UNREVIEWED = os.getenv('MERT_TRUST_UNREVIEWED', '').lower() in ('1', 'true', 'yes')

# The model is loaded with trust_remote_code: these are the files of the
# reviewed revision. Anything else needs MERT_TRUST_UNREVIEWED=true.
REVIEWED = {
    ('m-a-p/MERT-v1-95M', '12af15fef9d0ac838c3f475bfbbf26d2060dd4f5'): {
        'configuration_MERT.py': 'ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03',
        'modeling_MERT.py': '6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c',
        'pytorch_model.bin': 'a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd',
    },
}


class Silent(ValueError):
    """Nothing but silence: there is no music to embed."""


class Failure(Exception):
    """An error answer: http status, machine code, human message."""

    def __init__(self, status, code, message, headers=None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


def sha256(path):
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)

    return h.hexdigest()


def verify(model_dir):
    """Refuses a snapshot whose code or weights are not the reviewed ones."""
    expected = REVIEWED.get((MODEL, REVISION))
    if expected is None:
        if TRUST_UNREVIEWED:
            LOG.warning('unreviewed model %s@%s loaded with trust_remote_code', MODEL, REVISION)
            return False
        raise RuntimeError(f'{MODEL}@{REVISION} is not a reviewed revision; set MERT_TRUST_UNREVIEWED=true to load its code')

    for name, digest in expected.items():
        got = sha256(os.path.join(model_dir, name))
        if got != digest:
            raise RuntimeError(f'{name} does not match the reviewed revision {REVISION}: sha256 {got}')

    return True


# The checkpoint stores the positional convolution in the old weight_norm
# layout; torch converts it on load, but transformers still reports the
# two tensors as "newly initialized". They are checked by value instead.
WEIGHT_NORM = {
    'encoder.pos_conv_embed.conv.parametrizations.weight.original0': 'encoder.pos_conv_embed.conv.weight_g',
    'encoder.pos_conv_embed.conv.parametrizations.weight.original1': 'encoder.pos_conv_embed.conv.weight_v',
}


def check_weights(model, loading, model_dir):
    """Fails the start when any weight of the model did not come from the checkpoint."""
    missing = set(loading.get('missing_keys', []))
    unknown = missing - set(WEIGHT_NORM)
    if unknown or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise RuntimeError(f'checkpoint does not fill the model: missing {sorted(unknown)}, '
                           f"mismatched {loading.get('mismatched_keys')}, errors {loading.get('error_msgs')}")
    if not missing:
        return

    saved = torch.load(os.path.join(model_dir, 'pytorch_model.bin'), map_location='cpu', weights_only=True)
    state = model.state_dict()
    for new, old in WEIGHT_NORM.items():
        if new in missing and (old not in saved or not torch.equal(state[new], saved[old])):
            raise RuntimeError(f'{new} was not loaded from the checkpoint')
    del saved


def pick_device(name):
    """cpu, cuda or mps as asked; auto prefers cuda."""
    if name == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and torch.cuda.is_available():
        return name
    if name == 'mps' and torch.backends.mps.is_available():
        return name
    if name == 'cpu':
        return name
    raise RuntimeError(f'Requested device {name} is not available')


@asynccontextmanager
async def lifespan(app):
    """Loads the model once and proves it runs before the port answers ready."""
    torch.set_num_threads(int(os.getenv('MERT_THREADS', '4')))
    device = pick_device(os.getenv('MERT_DEVICE', 'cpu'))

    app.state.reviewed = verify(MODEL_DIR)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_DIR, local_files_only=True)
    model, loading = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True,
                                               use_safetensors=False, output_loading_info=True)
    check_weights(model, loading, MODEL_DIR)
    model = model.to(device).eval()
    if processor.sampling_rate != RATE:
        raise RuntimeError('Unsupported model sample rate')

    app.state.model = model
    app.state.processor = processor
    app.state.device = device
    app.state.lock = asyncio.Lock()
    app.state.pending = 0

    # a real forward pass: a broken checkpoint or dependency fails the start
    rng = np.random.default_rng(0)
    probe = embed(app.state, rng.standard_normal(2 * RATE).astype(np.float32) * 0.1, 'mean', 5, False, 30, True)
    if probe['dimensions'] != model.config.hidden_size:
        raise RuntimeError('Unexpected embedding size')

    app.state.ready = True
    LOG.info('mert ready: %s@%s on %s', MODEL, REVISION, device)
    yield


app = FastAPI(title='MERT local inference', version=SERVICE_VERSION, lifespan=lifespan)


@app.exception_handler(Failure)
async def on_failure(request, exc):
    """Every error has the same body: {"error": {"code", "message"}}."""
    return JSONResponse({'error': {'code': exc.code, 'message': exc.message}}, status_code=exc.status, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def on_invalid(request, exc):
    """Bad query parameters."""
    first = exc.errors()[0] if exc.errors() else {}
    where = '.'.join(str(x) for x in first.get('loc', []))
    return JSONResponse({'error': {'code': 'invalid_request', 'message': f"{where}: {first.get('msg', 'invalid')}"}}, status_code=422)


def authorize(request):
    """Bearer token when MERT_API_KEY is set."""
    if API_KEY and not hmac.compare_digest(request.headers.get('authorization', '').encode(),
                                          ('Bearer ' + API_KEY).encode()):
        raise Failure(401, 'unauthorized', 'Invalid API key')


def unit(vector):
    """L2 normalized copy and the norm it had."""
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise RuntimeError('Zero or non-finite embedding')

    return vector / norm, norm


def layer_count(model):
    """Hidden states of the model: the transformer input plus every layer."""
    return model.config.num_hidden_layers + 1


def parse_layer(value, count):
    """'mean' (all hidden states), 'last' or an index 0..count-1."""
    value = str(value).strip().lower()
    if value == 'mean':
        return 'mean'
    if value in ('last', '-1'):
        return count - 1
    try:
        index = int(value)
    except ValueError:
        index = -1
    if not 0 <= index < count:
        raise Failure(422, 'invalid_request', f'layer must be mean, last or 0..{count - 1}')

    return index


@torch.inference_mode()
def forward(state, audio, bounds):
    """Time-mean of every hidden state of every window: [windows, layers, dim] and frames per window."""
    model, processor = state.model, state.processor
    pooled, frames = [], []

    def run(batch):
        # windows of one batch have equal length: no padding, no mask
        inputs = processor([audio[s:e] for s, e in batch], sampling_rate=RATE, return_tensors='pt', padding=False)
        values = inputs['input_values'].to(state.device)
        hidden = model(input_values=values, output_hidden_states=True).hidden_states
        stack = torch.stack([h.float().mean(dim=1) for h in hidden], dim=1)  # [batch, layers, dim]
        pooled.append(stack.cpu().numpy().astype(np.float64))
        frames.extend([hidden[0].shape[1]] * len(batch))

    batch = []
    for bound in bounds:
        if batch and (len(batch) == BATCH or bound[1] - bound[0] != batch[0][1] - batch[0][0]):
            run(batch)
            batch = []
        batch.append(bound)
    if batch:
        run(batch)

    pooled = np.concatenate(pooled, axis=0)
    if not np.isfinite(pooled).all():
        raise RuntimeError('Non-finite model output')

    return pooled, np.asarray(frames, dtype=np.float64)


def loud(audio, bounds):
    """Which windows are not silence: RMS at or above MERT_SILENCE_DBFS."""
    floor = 10.0 ** (SILENCE_DBFS / 20.0)
    return [float(np.sqrt(np.mean(np.square(audio[s:e], dtype=np.float64)))) >= floor for s, e in bounds]


def embed(state, audio, layer, window_seconds, segments, segment_seconds, l2_normalize):
    """The track vector and, when asked, the vectors of its segments."""
    count = layer_count(state.model)
    every = list(windows(len(audio), int(round(window_seconds * RATE))))

    # The model normalizes every window to unit variance: digital silence
    # would be blown up to full scale noise and bend the track vector, so
    # silent windows are left out and counted.
    keep = loud(audio, every)
    bounds = [b for b, k in zip(every, keep) if k]
    if not bounds:
        raise Silent('Audio is silent')

    pooled, frames = forward(state, audio, bounds)

    # the layer choice: one hidden state or the plain mean of all of them
    chosen = pooled.mean(axis=1) if layer == 'mean' else pooled[:, layer, :]  # [windows, dim]

    raw = (chosen * frames[:, None]).sum(axis=0) / frames.sum()
    track, norm = unit(raw)

    # how close every window is to the track vector: cosine similarity, not a probability
    cosines = np.array([float(np.dot(unit(v)[0], track)) for v in chosen])
    neighbours = [float(np.dot(unit(chosen[i])[0], unit(chosen[i + 1])[0])) for i in range(len(chosen) - 1)]

    result = {
        'service_version': SERVICE_VERSION,
        'model': MODEL,
        'revision': REVISION,
        'device': state.device,
        'sample_rate': RATE,
        'duration': round(len(audio) / RATE, 3),
        'layer': layer,
        'layers': count,
        'dimensions': int(track.shape[0]),
        'window_seconds': window_seconds,
        'windows': len(bounds),
        'windows_silent': len(every) - len(bounds),
        'frames': int(frames.sum()),
        'normalized': bool(l2_normalize),
        'pooling': 'time_mean,' + ('layer_mean' if layer == 'mean' else 'layer_select') + ',window_frame_weighted_mean',
        'norm': round(norm, 6),
        'embedding': (track if l2_normalize else raw).astype(np.float32).tolist(),
        'window_similarity': {
            'score_type': 'cosine_similarity',
            'to_track_mean': round(float(cosines.mean()), 6),
            'to_track_min': round(float(cosines.min()), 6),
            'to_track_std': round(float(cosines.std()), 6),
            'adjacent_mean': round(float(np.mean(neighbours)), 6) if neighbours else None,
            'adjacent_min': round(float(np.min(neighbours)), 6) if neighbours else None,
        },
        'segments': [],
    }

    if segments:
        per = max(1, int(round(segment_seconds / window_seconds)))
        index = np.cumsum(keep) - 1  # position of a kept window in chosen
        for first, last in groups(len(every), per, MAX_SEGMENTS):
            used = [int(index[i]) for i in range(first, last) if keep[i]]
            if not used:
                continue  # a silent segment has no vector
            weight = frames[used]
            vector = (chosen[used] * weight[:, None]).sum(axis=0) / weight.sum()
            normal, _ = unit(vector)
            result['segments'].append({
                'start': round(every[first][0] / RATE, 3),
                'end': round(every[last - 1][1] / RATE, 3),
                'windows': len(used),
                'frames': int(weight.sum()),
                'similarity_to_track': round(float(np.dot(normal, track)), 6),
                'embedding': (normal if l2_normalize else vector).astype(np.float32).tolist(),
            })

    return result


def process(state, path, layer, window_seconds, segments, segment_seconds, l2_normalize):
    """Decode and embed one upload."""
    started = time.monotonic()
    audio = decode(path, MAX_SECONDS, DECODE_TIMEOUT)
    result = embed(state, audio, layer, window_seconds, segments, segment_seconds, l2_normalize)
    result['elapsed_ms'] = round((time.monotonic() - started) * 1000)

    return result


def describe(state):
    """The loaded model and the limits of the service."""
    return {'service_version': SERVICE_VERSION, 'model': MODEL, 'revision': REVISION,
            'reviewed': state.reviewed, 'device': state.device,
            'dimensions': state.model.config.hidden_size, 'sample_rate': RATE,
            'layers': layer_count(state.model), 'window_seconds': WINDOW_SECONDS,
            'max_segments': MAX_SEGMENTS, 'silence_dbfs': SILENCE_DBFS,
            'max_seconds': MAX_SECONDS, 'max_upload_bytes': MAX_BYTES,
            'license': 'CC-BY-NC-4.0'}


@app.get('/healthz')
def health():
    """Liveness."""
    return {'status': 'ok'}


@app.get('/readyz')
def ready(request: Request):
    """Readiness: the model is loaded and passed a forward pass."""
    if not getattr(request.app.state, 'ready', False):
        raise Failure(503, 'not_ready', 'Model is not loaded')

    return {'status': 'ready', 'model': MODEL, 'revision': REVISION}


@app.get('/v1/info')
def info(request: Request):
    """Model, revision, dimensions, limits."""
    authorize(request)
    if not getattr(request.app.state, 'ready', False):
        raise Failure(503, 'not_ready', 'Model is not loaded')

    return describe(request.app.state)


@app.post('/v1/embed')
async def endpoint(request: Request,
                   layer: str = Query('mean'),
                   window_seconds: float = Query(WINDOW_SECONDS, ge=1, le=30),
                   segments: bool = False,
                   segment_seconds: float = Query(30, ge=1, le=600),
                   normalize: bool = True):
    """Raw audio bytes in the body, the embedding as JSON."""
    authorize(request)
    state = request.app.state
    if not getattr(state, 'ready', False):
        raise Failure(503, 'not_ready', 'Model is not loaded')

    chosen = parse_layer(layer, layer_count(state.model))

    # one inference at a time; a short queue waits, the rest is told to retry
    if state.pending > MAX_QUEUE:
        raise Failure(429, 'busy', 'Inference worker busy', headers={'Retry-After': '5'})

    state.pending += 1
    try:
        with tempfile.TemporaryDirectory(prefix='mert-') as tmp:
            # the upload never stays: the folder goes with the request
            path = os.path.join(tmp, 'audio')
            size = 0
            with open(path, 'wb') as handle:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise Failure(413, 'too_large', 'Upload too large')
                    handle.write(chunk)
            if size == 0:
                raise Failure(400, 'invalid_audio', 'Empty upload')

            async with state.lock:
                try:
                    return await run_in_threadpool(process, state, path, chosen, window_seconds,
                                                   segments, segment_seconds, normalize)
                except TooShort as exc:
                    raise Failure(422, 'too_short', str(exc)) from exc
                except Silent as exc:
                    raise Failure(422, 'silent', str(exc)) from exc
                except ValueError as exc:
                    raise Failure(422, 'invalid_audio', str(exc)) from exc
                except Failure:
                    raise
                except Exception as exc:
                    LOG.exception('Inference failed')
                    raise Failure(500, 'internal', 'Inference failed') from exc
    finally:
        state.pending -= 1

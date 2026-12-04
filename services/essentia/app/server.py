# SPDX-License-Identifier: AGPL-3.0-only
"""HTTP service around Essentia: the models are loaded once at start into
analysis processes that stay alive (worker.py, one per MAX_CONCURRENT);
every request is decoded by a bounded ffmpeg and handed to one of them.
Nothing is downloaded at runtime."""
import asyncio
import hashlib
import hmac
import os
import queue
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import worker

MAX_BYTES = int(os.getenv('MAX_UPLOAD_BYTES', '209715200'))
MAX_SECONDS = int(os.getenv('MAX_AUDIO_SECONDS', '1800'))
TIMEOUT = int(os.getenv('ANALYSIS_TIMEOUT_SECONDS', '300'))
UPLOAD_TIMEOUT = int(os.getenv('UPLOAD_TIMEOUT_SECONDS', '120'))
TOKEN = os.getenv('API_TOKEN', '')
TEMP_DIR = os.getenv('TEMP_DIR', '/tmp')
SOURCE_URL = os.getenv('SOURCE_URL', '')
MODELS_DIR = os.getenv('ESSENTIA_MODELS_DIR', '/models/essentia')
# extractors to load: "all" (everything in the folder), "none", or names
MODELS = os.getenv('ESSENTIA_MODELS', 'all').strip()
# ready only with at least one model loaded
MODELS_REQUIRED = os.getenv('ESSENTIA_MODELS_REQUIRED', 'true').lower() in ('1', 'true', 'yes')
CONCURRENT = max(int(os.getenv('MAX_CONCURRENT', '1')), 1)
SLOTS = asyncio.Semaphore(CONCURRENT)

STATE = {'models': None, 'version': None, 'error': None}
WORKERS = queue.Queue()


def load_models():
    """Starts the analysis processes; each imports essentia and loads the models."""
    enabled = MODELS.lower() != 'none'
    only = None if MODELS.lower() in ('', 'all', 'none') else {m.strip() for m in MODELS.split(',') if m.strip()}

    for _ in range(CONCURRENT):
        w = worker.Worker(MODELS_DIR, only, enabled)
        w.start()
        if 'error' in w.info:
            raise RuntimeError(w.info['error'])
        STATE['version'], STATE['models'] = w.info['version'], w.info['models']
        WORKERS.put(w)


@asynccontextmanager
async def lifespan(app):
    try:
        await asyncio.to_thread(load_models)
    except Exception as exc:  # the service stays up and says why it is not ready
        STATE['error'] = str(exc)[:300]
    yield
    while not WORKERS.empty():
        WORKERS.get().stop()


app = FastAPI(title='Essentia Worker', version='2.0.0', lifespan=lifespan)


@app.middleware('http')
async def source_notice(request, call_next):
    response = await call_next(request)
    if SOURCE_URL:
        response.headers['Link'] = f'<{SOURCE_URL}>; rel="source"'
    return response


class APIError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


@app.exception_handler(APIError)
async def handle_error(request, exc):
    return JSONResponse(status_code=exc.status, content={'error': {'code': exc.code, 'message': exc.message}})


async def process(*args, timeout, code):
    # Output goes to dedicated files or /dev/null; never buffer decoder output.
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.DEVNULL,
                                                stderr=asyncio.subprocess.DEVNULL)
    try:
        await asyncio.wait_for(proc.wait(), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()
        raise
    if proc.returncode:
        raise APIError(422 if code == 'decode_failed' else 500, code, 'Audio decoding or analysis failed')


def loaded():
    """What is in memory: (models description, problem or None)."""
    if STATE['error']:
        return None, 'essentia failed to start: ' + STATE['error']
    if STATE['version'] is None:
        return None, 'starting'
    described = STATE['models'] or {'extractors': [], 'heads': [], 'warnings': []}
    if MODELS_REQUIRED and not described['extractors']:
        why = '; '.join(described['warnings']) or 'no model files in ' + MODELS_DIR
        return described, 'no model loaded: ' + why
    return described, None


@app.get('/health')
async def health():
    """Liveness: the process answers."""
    return {'status': 'ok', 'provider': 'essentia', 'version': STATE['version'], 'source_url': SOURCE_URL or None}


@app.get('/ready')
async def ready():
    """Readiness: essentia imported and the models are in memory."""
    described, problem = loaded()
    if problem:
        return JSONResponse(status_code=503, content={'error': {'code': 'not_ready', 'message': problem},
                                                      'models': described})
    return {'status': 'ready', 'provider': 'essentia', 'version': STATE['version'], 'models': described}


@app.get('/v1/capabilities')
async def capabilities():
    described, _ = loaded()
    return {'max_upload_bytes': MAX_BYTES, 'max_audio_seconds': MAX_SECONDS,
            'models_enabled': bool(described and described['extractors']),
            'audio_embeddings': bool(described and described['extractors']),
            'models': described, 'input': 'raw audio bytes', 'source_url': SOURCE_URL or None}


def run(wav, deadline):
    """The analysis in a free analysis process; it is killed at the deadline."""
    w = WORKERS.get()
    try:
        return w.analyze(wav, max(deadline - time.monotonic(), 1))
    except worker.Failed as exc:
        raise APIError(exc.status, exc.code, exc.message)
    finally:
        WORKERS.put(w)


@app.post('/v1/analyze')
async def analyze_route(request: Request):
    if TOKEN and not hmac.compare_digest(request.headers.get('authorization', '').encode(), ('Bearer ' + TOKEN).encode()):
        raise APIError(401, 'unauthorized', 'Invalid bearer token')
    if request.headers.get('content-encoding', 'identity').lower() != 'identity':
        raise APIError(415, 'unsupported_encoding', 'Send uncompressed HTTP body')
    length = request.headers.get('content-length')
    if length is not None:
        try:
            n = int(length)
        except ValueError:
            raise APIError(400, 'invalid_length', 'Invalid Content-Length')
        if n > MAX_BYTES:
            raise APIError(413, 'upload_too_large', 'Audio exceeds limit')
        if n <= 0:
            raise APIError(400, 'empty_audio', 'Empty audio body')
    _, problem = loaded()
    if problem:
        raise APIError(503, 'not_ready', problem)
    if SLOTS.locked():
        return JSONResponse(status_code=429, headers={'Retry-After': '5'},
                            content={'error': {'code': 'busy', 'message': 'All analysis slots occupied'}})
    await SLOTS.acquire()
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='essentia-', dir=TEMP_DIR) as tmp:
            src, wav = str(Path(tmp) / 'input.audio'), str(Path(tmp) / 'decoded.wav')
            sha, size = hashlib.sha256(), 0
            try:
                async with asyncio.timeout(UPLOAD_TIMEOUT):
                    with open(src, 'wb') as f:
                        async for chunk in request.stream():
                            size += len(chunk)
                            if size > MAX_BYTES:
                                raise APIError(413, 'upload_too_large', 'Audio exceeds limit')
                            sha.update(chunk)
                            f.write(chunk)
            except TimeoutError:
                raise APIError(408, 'upload_timeout', 'Upload timed out')
            if not size:
                raise APIError(400, 'empty_audio', 'Empty audio body')

            deadline = time.monotonic() + TIMEOUT
            try:
                # Bounded decoding; never follow remote playlist references.
                await process('ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist', 'file',
                              '-format_whitelist', 'mp3,wav,flac,aac,mov,ogg,aiff,asf,matroska,webm',
                              '-threads', '1', '-i', src, '-map', '0:a:0', '-vn', '-sn', '-dn', '-map_metadata', '-1',
                              '-t', str(MAX_SECONDS + 1), '-ac', '1', '-ar', '44100', '-c:a', 'pcm_f32le', '-f', 'wav', wav,
                              timeout=TIMEOUT, code='decode_failed')
            except asyncio.TimeoutError:
                raise APIError(504, 'timeout', 'Decoding exceeded deadline')
            # pcm_f32le mono 44.1 kHz: the duration follows from the size
            seconds = max(Path(wav).stat().st_size - 128, 0) / (4 * 44100)
            if seconds > MAX_SECONDS:
                raise APIError(413, 'audio_too_long', 'Decoded audio exceeds duration limit')
            if seconds <= 0:
                raise APIError(422, 'invalid_audio', 'No decoded samples')

            # the thread only waits for the analysis process; it keeps the
            # slot and the temp folder until that answers or is killed
            work = asyncio.ensure_future(asyncio.to_thread(run, wav, deadline))
            try:
                result = await asyncio.shield(work)
            except asyncio.CancelledError:
                await asyncio.wait([work])
                raise
            result['technical'].update({'source_size_bytes': size, 'source_sha256': sha.hexdigest()})
            result['elapsed_ms'] = round((time.monotonic() - started) * 1000)
            return result
    finally:
        SLOTS.release()

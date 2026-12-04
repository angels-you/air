# SPDX-License-Identifier: AGPL-3.0-only
"""HTTP contract tests: real ffmpeg, the analysis itself is faked, so
neither essentia nor weights are needed. tests/smoke.py runs the real one."""
import io
import sys
import tempfile
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import server
from fastapi.testclient import TestClient


def wav(seconds=1):
    b = io.BytesIO()
    with wave.open(b, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b'\0\0' * 44100 * seconds)
    return b.getvalue()


@pytest.fixture
def client():
    # no essentia import: the state says "loaded, models not required"
    with patch.object(server, 'load_models', lambda: server.STATE.update(version='test', models=None, error=None)), \
            patch.object(server, 'MODELS_REQUIRED', False), patch.object(server, 'TOKEN', ''):
        with TestClient(server.app) as c:
            yield c


def test_limits_and_auth(client):
    with patch.object(server, 'TOKEN', 'secret'), patch.object(server, 'MAX_BYTES', 5):
        assert client.post('/v1/analyze', content=b'x').status_code == 401
        h = {'Authorization': 'Bearer secret'}
        assert client.post('/v1/analyze', content=b'123456', headers=h).status_code == 413
        assert client.post('/v1/analyze', content=b'', headers=h).status_code == 400


def test_invalid_audio(client):
    r = client.post('/v1/analyze', content=b'not an audio file')
    assert r.status_code == 422 and r.json()['error']['code'] == 'decode_failed'


def test_too_long(client):
    with patch.object(server, 'MAX_SECONDS', 1):
        r = client.post('/v1/analyze', content=wav(3))
    assert r.status_code == 413 and r.json()['error']['code'] == 'audio_too_long'


def test_ready_requires_models(client):
    assert client.get('/health').status_code == 200
    assert client.get('/ready').status_code == 200
    with patch.object(server, 'MODELS_REQUIRED', True):
        r = client.get('/ready')
        assert r.status_code == 503 and r.json()['error']['code'] == 'not_ready'
        r = client.post('/v1/analyze', content=wav())
        assert r.status_code == 503 and r.json()['error']['code'] == 'not_ready'


def test_roundtrip_and_cleanup(client):
    seen = {}

    def fake(path, deadline):
        seen['size'] = Path(path).stat().st_size
        return {'schema_version': 2, 'provider': 'essentia', 'status': 'complete', 'technical': {}}

    data = wav()
    with tempfile.TemporaryDirectory() as d, patch.object(server, 'TEMP_DIR', d), patch.object(server, 'run', fake):
        r = client.post('/v1/analyze', content=data)
        assert r.status_code == 200, r.text
        assert r.json()['technical']['source_size_bytes'] == len(data)
        assert seen['size'] > 44100 * 4  # decoded to float32 mono 44.1 kHz
        assert list(Path(d).iterdir()) == []


def test_analysis_errors_keep_their_code(client):
    def short(path, deadline):
        raise server.APIError(422, 'too_short', 'essentia needs at least 3 s of audio')

    with patch.object(server, 'run', short):
        r = client.post('/v1/analyze', content=wav())
    assert r.status_code == 422 and r.json()['error']['code'] == 'too_short'

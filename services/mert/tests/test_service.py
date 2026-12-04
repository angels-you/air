"""Tests with the real model; skipped unless MERT_MODEL_DIR has the snapshot."""

import math
import os
import subprocess

import pytest

MODEL_DIR = os.getenv('MERT_MODEL_DIR', '/opt/model')
pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(MODEL_DIR, 'pytorch_model.bin')),
                                reason='no MERT snapshot in MERT_MODEL_DIR')


@pytest.fixture(scope='module')
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        yield c


def audio(tmp_path, expr, seconds, name='a.wav'):
    """A synthetic file: no music of anybody is used in tests."""
    path = tmp_path / name
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'{expr}:duration={seconds}',
                    '-ar', '24000', '-ac', '1', str(path)], check=True)
    return path.read_bytes()


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def test_ready_and_info(client):
    assert client.get('/readyz').json()['status'] == 'ready'
    info = client.get('/v1/info').json()
    assert info['dimensions'] == 768 and info['layers'] == 13 and info['sample_rate'] == 24000
    assert info['license'] == 'CC-BY-NC-4.0'


def test_embed_is_deterministic(client, tmp_path):
    body = audio(tmp_path, 'sine=frequency=440', 12)
    a = client.post('/v1/embed', content=body).json()
    b = client.post('/v1/embed', content=body).json()
    assert a['embedding'] == b['embedding']
    assert a['dimensions'] == 768 == len(a['embedding'])
    assert a['layer'] == 'mean' and a['windows'] == 3 and a['normalized'] is True
    assert abs(norm(a['embedding']) - 1) < 1e-4
    assert abs(a['duration'] - 12) < 0.01
    assert a['segments'] == []


def test_segments_and_layers(client, tmp_path):
    body = audio(tmp_path, 'sine=frequency=220', 23)
    r = client.post('/v1/embed?segments=true&segment_seconds=10&layer=7', content=body).json()
    assert r['layer'] == 7 and r['windows'] == 5
    assert [(s['start'], s['end']) for s in r['segments']] == [(0.0, 10.0), (10.0, 20.0), (20.0, 23.0)]
    assert all(len(s['embedding']) == 768 and abs(norm(s['embedding']) - 1) < 1e-4 for s in r['segments'])
    last = client.post('/v1/embed?layer=last', content=body).json()
    assert last['layer'] == 12 and last['embedding'] != r['embedding']


def test_errors(client, tmp_path):
    r = client.post('/v1/embed', content=b'')
    assert r.status_code == 400 and r.json()['error']['code'] == 'invalid_audio'
    r = client.post('/v1/embed', content=b'garbage' * 100)
    assert r.status_code == 422 and r.json()['error']['code'] == 'invalid_audio'
    r = client.post('/v1/embed', content=audio(tmp_path, 'sine=frequency=440', 0.3))
    assert r.status_code == 422 and r.json()['error']['code'] == 'too_short'
    r = client.post('/v1/embed?layer=13', content=b'x')
    assert r.status_code == 422 and r.json()['error']['code'] == 'invalid_request'
    r = client.post('/v1/embed?window_seconds=0', content=b'x')
    assert r.status_code == 422 and r.json()['error']['code'] == 'invalid_request'


def test_silence_is_not_embedded(client, tmp_path):
    r = client.post('/v1/embed', content=audio(tmp_path, 'anullsrc=r=24000:cl=mono', 6))
    assert r.status_code == 422 and r.json()['error']['code'] == 'silent'


def test_silent_windows_are_left_out(client, tmp_path):
    # 10 s of tone, then 10 s of silence
    body = audio(tmp_path, "aevalsrc='if(lt(t,10),0.3*sin(2*PI*330*t),0)':s=24000", 20)
    r = client.post('/v1/embed?segments=true&segment_seconds=5', content=body).json()
    assert r['windows'] == 2 and r['windows_silent'] == 2
    assert [(s['start'], s['end']) for s in r['segments']] == [(0.0, 5.0), (5.0, 10.0)]
    tone = client.post('/v1/embed', content=audio(tmp_path, "aevalsrc='0.3*sin(2*PI*330*t)':s=24000", 10, 'b.wav')).json()
    dot = sum(x * y for x, y in zip(r['embedding'], tone['embedding']))
    assert dot > 0.9999

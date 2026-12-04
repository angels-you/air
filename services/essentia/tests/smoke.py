# SPDX-License-Identifier: AGPL-3.0-only
"""Run against a real, running service. Generates synthetic audio, not artist music."""
import hashlib
import io
import json
import math
import os
import struct
import urllib.error
import urllib.request
import wave

BASE = os.getenv('ESSENTIA_URL', 'http://127.0.0.1:8091').rstrip('/')
TOKEN = os.getenv('API_TOKEN', '')


def request(path, data=None):
    h = {'Accept': 'application/json', 'Content-Type': 'application/octet-stream'}
    if TOKEN:
        h['Authorization'] = 'Bearer ' + TOKEN
    req = urllib.request.Request(BASE + path, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=480) as r:
        return json.load(r)


def synthetic(seconds=16):
    """An A minor chord with a 120 bpm kick."""
    b = io.BytesIO()
    with wave.open(b, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        frames = bytearray()
        for i in range(44100 * seconds):
            t = i / 44100
            v = .12 * sum(math.sin(2 * math.pi * f * t) for f in (220, 261.6256, 329.6276))
            v += .25 * math.exp(-25 * (t % .5)) * math.sin(2 * math.pi * 80 * t)
            frames.extend(struct.pack('<h', int(v * 32767)))
        w.writeframes(frames)
    return b.getvalue()


def main():
    ready = request('/ready')
    loaded = [e['name'] for e in ready['models']['extractors']]
    print('loaded', loaded, len(ready['models']['heads']), 'heads')

    data = synthetic()
    out = request('/v1/analyze', data)
    assert out['schema_version'] == 2 and out['provider'] == 'essentia', out
    assert out['status'] == 'complete', out['warnings']
    assert out['technical']['source_sha256'] == hashlib.sha256(data).hexdigest()
    assert abs(out['technical']['duration_seconds'] - 16) < .05
    assert abs(out['music']['rhythm']['bpm'] - 120) < 3, out['music']['rhythm']['bpm']
    assert out['music']['tonal']['key'] == 'A' and out['music']['tonal']['scale'] == 'minor', out['music']['tonal']
    assert len(out['descriptors']['spectral']['mfcc']['mean']) == 13
    assert len(out['embeddings']) == len(loaded)
    for e in out['embeddings']:
        assert len(e['vector']) == e['dimensions'] and abs(sum(x * x for x in e['vector']) - 1) < 1e-3
    if loaded:
        assert out['models']['score_type'] == 'model_output'
    print('analyze OK', out['elapsed_ms'], 'ms', out['timings_ms'])

    for body, status, code in ((b'not an audio file', 422, 'decode_failed'), (synthetic(1), 422, 'too_short')):
        try:
            request('/v1/analyze', body)
        except urllib.error.HTTPError as exc:
            assert exc.code == status and json.load(exc)['error']['code'] == code, exc
        else:
            raise AssertionError('invalid file accepted')
    print('smoke tests passed')


if __name__ == '__main__':
    main()

"""Tests of the HTTP routes with the in-process test client."""

import io
import os
import sys
import time

import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from test_analyze import song  # noqa: E402

RAW = {"Content-Type": "application/octet-stream"}


def wav(seconds):
    buf = io.BytesIO()
    sf.write(buf, song(seconds), 22050, format="WAV")
    return buf.getvalue()


def wait_ready(client):
    for _ in range(600):
        if client.get("/ready").status_code == 200:
            return
        time.sleep(0.1)
    raise AssertionError("not ready")


def test_routes():
    with TestClient(server.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        wait_ready(client)
        assert client.get("/ready").json()["engine"] == "librosa"

        r = client.post("/v1/analyze", content=wav(8.0), headers=RAW)
        assert r.status_code == 200
        body = r.json()
        assert body["engine"] == "librosa" and body["sample_rate"] == 22050
        assert abs(body["audio_seconds"] - 8.0) < 0.01
        assert body["features"]["key"] == "A" and body["data"]["beats"]

        r = client.post("/v1/analyze", content=b"junk", headers=RAW)
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_audio"

        r = client.post("/v1/analyze", content=wav(0.3), headers=RAW)
        assert r.status_code == 422 and r.json()["error"]["code"] == "too_short"

        r = client.post("/v1/analyze", content=b"", headers=RAW)
        assert r.status_code == 400

        r = client.post("/v1/analyze", content=b"x", headers={"Content-Type": "audio/wav"})
        assert r.status_code == 415


def test_api_key(monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "secret")
    with TestClient(server.app) as client:
        wait_ready(client)
        assert client.post("/v1/analyze", content=b"x", headers=RAW).status_code == 401
        r = client.post("/v1/analyze", content=b"junk", headers={**RAW, "Authorization": "Bearer secret"})
        assert r.status_code == 422


def test_not_ready(monkeypatch):
    with TestClient(server.app) as client:
        wait_ready(client)
        monkeypatch.setitem(server.state, "ready", False)
        r = client.get("/ready")
        assert r.status_code == 503 and r.json()["error"]["code"] == "not_ready"
        assert client.post("/v1/analyze", content=b"x", headers=RAW).status_code == 503

"""Tests of the HTTP routes with the in-process test client."""

import io
import os
import sys
import time

import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from test_condense import CHORUS, VERSE, join, section, valid  # noqa: E402

RAW = {"Content-Type": "application/octet-stream"}


def wav(y):
    buf = io.BytesIO()
    sf.write(buf, y, 22050, format="WAV")
    return buf.getvalue()


def wait_ready(client):
    for _ in range(600):
        if client.get("/ready").status_code == 200:
            return
        time.sleep(0.1)
    raise AssertionError("not ready")


def test_routes():
    song = wav(join(section(VERSE), section(CHORUS, "bright"), section(VERSE), section(CHORUS, "bright")))

    with TestClient(server.app) as client:
        assert client.get("/health").json() == {"status": "ok", "engine": "condense", "version": server.VERSION}
        wait_ready(client)
        assert client.get("/ready").json()["engine"] == "condense"

        r = client.post("/v1/condense", content=song, headers=RAW)
        assert r.status_code == 200
        body = r.json()
        assert set(body) == {"engine", "version", "elapsed_ms", "duration", "condensed_seconds", "ratio", "tempo", "block_seconds", "threshold", "segments", "groups", "warnings"}
        assert set(body["segments"][0]) == {"start", "end", "group", "rank", "repeats", "covers"}
        assert set(body["groups"][0]) == {"id", "repeats", "seconds", "similarity", "members"}
        assert body["engine"] == "condense" and body["duration"] == 64.0 and body["threshold"] == 0.7
        assert 30.0 <= valid(body) <= 36.0

        # the options of the query reach the algorithm
        r = client.post("/v1/condense?block_seconds=10&threshold=0.8&min_keep_seconds=64", content=song, headers=RAW)
        body = r.json()
        assert r.status_code == 200 and body["threshold"] == 0.8 and body["ratio"] == 1
        assert abs(body["block_seconds"] - 10.0) < 1.01

        for query in ("block_seconds=4", "block_seconds=16", "block_seconds=x", "threshold=0", "threshold=1.5", "threshold=nan", "min_keep_seconds=-1"):
            r = client.post("/v1/condense?" + query, content=song, headers=RAW)
            assert r.status_code == 400 and r.json()["error"]["code"] == "bad_request", query

        r = client.post("/v1/condense", content=b"junk", headers=RAW)
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_audio"

        r = client.post("/v1/condense", content=wav(section(VERSE)[:7000]), headers=RAW)
        assert r.status_code == 422 and r.json()["error"]["code"] == "too_short"

        # a short track is not an error: all of it is kept
        r = client.post("/v1/condense", content=wav(section(VERSE[:2])), headers=RAW)
        assert r.status_code == 200 and r.json()["ratio"] == 1 and len(r.json()["segments"]) == 1

        r = client.post("/v1/condense", content=b"", headers=RAW)
        assert r.status_code == 400

        r = client.post("/v1/condense", content=b"x", headers={"Content-Type": "audio/wav"})
        assert r.status_code == 415


def test_api_key(monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "secret")
    with TestClient(server.app) as client:
        wait_ready(client)
        assert client.post("/v1/condense", content=b"x", headers=RAW).status_code == 401
        r = client.post("/v1/condense", content=b"junk", headers={**RAW, "Authorization": "Bearer secret"})
        assert r.status_code == 422


def test_not_ready(monkeypatch):
    with TestClient(server.app) as client:
        wait_ready(client)
        monkeypatch.setitem(server.state, "ready", False)
        r = client.get("/ready")
        assert r.status_code == 503 and r.json()["error"]["code"] == "not_ready"
        assert client.post("/v1/condense", content=b"x", headers=RAW).status_code == 503


def test_too_large(monkeypatch):
    monkeypatch.setattr(server, "MAX_BYTES", 10)
    with TestClient(server.app) as client:
        wait_ready(client)
        r = client.post("/v1/condense", content=b"x" * 11, headers=RAW)
        assert r.status_code == 413 and r.json()["error"]["code"] == "invalid_audio"


def test_timeout(monkeypatch):
    monkeypatch.setattr(server, "condense", lambda *a: (_ for _ in ()).throw(server.AudioError("processing timed out", "timeout")))
    with TestClient(server.app) as client:
        wait_ready(client)
        r = client.post("/v1/condense", content=b"x", headers=RAW)
        assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"

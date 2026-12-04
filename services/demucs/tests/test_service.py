"""Tests of the service with a deterministic fake model (no weights needed).

Run from services/demucs: python -m pytest tests -q
Needs the service requirements, ffmpeg in PATH, httpx and pytest.
"""
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from service import app as svc

RATE = 44100
HEADERS = {"Authorization": "Bearer secret", "Content-Type": "application/octet-stream"}


class FakeModel:
    sources = ["drums", "bass", "other", "vocals"]
    samplerate = RATE
    audio_channels = 2


def fake_inference(model, mix, **kwargs):
    """Vocals get the left channel, drums the right one, bass and other nothing."""
    out = torch.zeros(mix.shape[0], 4, *mix.shape[1:])
    out[:, 3, 0] = mix[:, 0]
    out[:, 0, 1] = mix[:, 1]
    return out


def wav(left, right):
    b = io.BytesIO()
    sf.write(b, np.column_stack((left, right)).astype(np.float32), RATE, format="WAV", subtype="FLOAT")
    return b.getvalue()


def tone(seconds, hz, level):
    t = np.arange(int(seconds * RATE)) / RATE
    return level * np.sin(2 * np.pi * hz * t)


@pytest.fixture
def client(tmp_path):
    with patch.object(svc, "WORK", tmp_path), patch.object(svc, "TOKEN", "secret"), \
         patch.object(svc, "load", return_value=(FakeModel(), "cpu")), \
         patch.object(svc, "apply_model", side_effect=fake_inference):
        with TestClient(svc.app) as c:
            yield c
        assert list(tmp_path.iterdir()) == [], "work files left behind"


def unpack(res):
    assert res.status_code == 200, res.text[:300]
    z = zipfile.ZipFile(io.BytesIO(res.content))
    assert z.testzip() is None
    return z, json.loads(z.read("manifest.json"))


def test_ready_and_auth(client):
    r = client.get("/readyz").json()
    assert r["status"] == "ready" and r["model"] == svc.MODEL and r["sample_rate"] == RATE
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=HEADERS).json()["sources"] == FakeModel.sources
    assert client.post("/v1/separate", content=b"x", headers={"Content-Type": "application/octet-stream"}).status_code == 401


def test_errors(client, tmp_path):
    def code(res):
        return res.status_code, res.json()["code"]

    assert code(client.post("/v1/separate", headers=HEADERS, content=b"")) == (400, "invalid_audio")
    assert code(client.post("/v1/separate", headers=HEADERS, content=b"not audio")) == (422, "invalid_audio")
    assert code(client.post("/v1/separate", headers=HEADERS, content=wav(tone(0.2, 440, 0.2), tone(0.2, 440, 0.2)))) == (422, "too_short")
    assert code(client.post("/v1/separate?bits=8", headers=HEADERS, content=b"x")) == (422, "invalid_request")
    assert code(client.post("/v1/separate", headers={**HEADERS, "Content-Type": "audio/wav"}, content=b"x")) == (415, "invalid_request")

    sound = wav(tone(2, 440, 0.2), tone(2, 440, 0.2))
    with patch.object(svc, "MAX_BYTES", 5):
        assert code(client.post("/v1/separate", headers=HEADERS, content=sound)) == (413, "too_large")
    with patch.object(svc, "MAX_SECONDS", 1):
        assert code(client.post("/v1/separate", headers=HEADERS, content=sound)) == (413, "too_long")

    # a failed request leaves nothing and frees the worker
    assert list(tmp_path.iterdir()) == []
    assert client.post("/v1/separate", headers=HEADERS, content=sound).status_code == 200


def test_separate(client):
    # 10 s: the voice (left) sings from second 2 to second 6, the drums (right) play all the time
    voice = np.concatenate((np.zeros(2 * RATE), tone(4, 440, 0.2), np.zeros(4 * RATE)))
    drums = tone(10, 110, 0.4)

    for fmt, bits in (("wav", 16), ("flac", 24)):
        z, m = unpack(client.post(f"/v1/separate?format={fmt}&bits={bits}", headers=HEADERS, content=wav(voice, drums)))

        names = ["vocals", "drums", "bass", "other", "instrumental"]
        assert set(z.namelist()) == {"manifest.json"} | {f"{n}.{fmt}" for n in names}
        assert [s["name"] for s in m["stems"]] == names
        assert all(s["bytes"] == len(z.read(s["file"])) for s in m["stems"])
        assert m["sample_rate"] == RATE and m["channels"] == 2 and m["duration_seconds"] == 10.0
        assert m["gain"] == 1.0 and m["format"] == fmt and m["bits"] == bits

        audio = {n: sf.read(io.BytesIO(z.read(f"{n}.{fmt}")))[0] for n in names}
        assert all(a.shape == (10 * RATE, 2) for a in audio.values())
        assert np.allclose(audio["vocals"][:, 0], voice, atol=1e-3)
        assert np.allclose(audio["instrumental"], audio["drums"] + audio["bass"] + audio["other"], atol=1e-3)

        f = m["features"]
        # energies: voice 0.2^2/2 * 4 s on one of two channels, drums 0.4^2/2 * 10 s
        assert f["vocals_energy_ratio"] == pytest.approx(0.0909, abs=1e-3)
        assert f["drums_energy_ratio"] == pytest.approx(0.9091, abs=1e-3)
        assert f["bass_energy_ratio"] == 0 and f["other_energy_ratio"] == 0
        assert f["bass_rms_dbfs"] is None and f["bass_peak_dbfs"] is None
        assert f["drums_peak_dbfs"] == pytest.approx(-7.96, abs=0.05)
        assert f["drums_active_ratio"] == 1.0 and f["bass_active_ratio"] == 0.0
        assert f["vocals_to_instrumental_db"] == pytest.approx(-10.0, abs=0.05)
        assert f["vocal_presence"] == pytest.approx(0.4, abs=0.02)
        assert f["vocals_active_seconds"] == pytest.approx(4.0, abs=0.2)
        assert f["vocals_first_seconds"] == pytest.approx(2.0, abs=0.1)
        assert f["vocals_last_seconds"] == pytest.approx(6.0, abs=0.1)
        assert f["vocals_detected"] is True and f["vocal_segments_count"] == 1
        assert f["vocals_active_to_instrumental_db"] == pytest.approx(-6.02, abs=0.1)
        assert m["data"]["vocal_segments"] == [{"start": f["vocals_first_seconds"], "end": f["vocals_last_seconds"]}]


def test_instrumental_reads_as_no_vocals(client):
    # only bleed in the vocals stem: 30 dB under the mix
    z, m = unpack(client.post("/v1/separate", headers=HEADERS, content=wav(tone(5, 440, 0.01), tone(5, 110, 0.4))))
    f = m["features"]
    assert f["vocal_presence"] == 0 and f["vocals_detected"] is False
    assert f["vocals_first_seconds"] is None and f["vocals_active_rms_dbfs"] is None
    assert m["data"]["vocal_segments"] == []
    assert f["vocals_energy_ratio"] < 0.001


def test_silence(client):
    z, m = unpack(client.post("/v1/separate", headers=HEADERS, content=wav(np.zeros(2 * RATE), np.zeros(2 * RATE))))
    f = m["features"]
    assert f["vocals_energy_ratio"] is None and f["vocals_rms_dbfs"] is None
    assert f["vocal_presence"] == 0 and f["vocal_presence_audible"] is None and f["vocals_detected"] is False
    assert not sf.read(io.BytesIO(z.read("vocals.wav")))[0].any()


def test_gain_keeps_relative_levels(client):
    # both stems at full scale: the instrumental is fine, nothing clips, one gain for all
    z, m = unpack(client.post("/v1/separate?bits=24", headers=HEADERS, content=wav(tone(2, 440, 1.0), tone(2, 110, 1.0))))
    assert 0.99 < m["gain"] < 1.0
    vocals = sf.read(io.BytesIO(z.read("vocals.wav")))[0]
    assert np.abs(vocals).max() == pytest.approx(0.999, abs=1e-3)
    assert m["features"]["vocals_peak_dbfs"] == pytest.approx(0.0, abs=0.01)  # measured before the gain


def test_blocks_are_seamless(client):
    # several cross-faded blocks give the same signal as one pass
    voice, drums = tone(70, 440, 0.2), tone(70, 110, 0.4)
    with patch.object(svc, "BLOCK_SECONDS", 20.0):
        z, m = unpack(client.post("/v1/separate?bits=24", headers=HEADERS, content=wav(voice, drums)))
    vocals = sf.read(io.BytesIO(z.read("vocals.wav")))[0]
    assert vocals.shape == (70 * RATE, 2)
    assert np.allclose(vocals[:, 0], voice, atol=1e-4)
    assert m["features"]["vocal_presence"] == 1.0


def test_blocks():
    assert svc.blocks(70, 60, 2, 15) == [(0, 70)]
    assert svc.blocks(60, 60, 2, 15) == [(0, 60)]
    assert svc.blocks(75, 60, 2, 15) == [(0, 60), (58, 75)]
    assert svc.blocks(200, 60, 2, 15) == [(0, 60), (58, 118), (116, 176), (174, 200)]
    assert svc.blocks(10, 60, 2, 15) == [(0, 10)]


def test_segments():
    flags = np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0], dtype=bool)
    with patch.object(svc, "VOCAL_JOIN_SECONDS", 2.0), patch.object(svc, "VOCAL_MIN_SECONDS", 2.0):
        # the one window gap is closed, the lone last window dropped
        assert svc.segments(flags, 1.0, 13.0) == [[1.0, 7.0]]
    assert svc.segments(np.zeros(5, dtype=bool), 1.0, 5.0) == []

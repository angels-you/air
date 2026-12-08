"""API and real ffmpeg decode tests, with the whisper model stubbed."""
import io
import math
import struct
import sys
import time
import types
import wave
from types import SimpleNamespace as NS

import pytest

LINES = []  # what the fake model answers
PROBS = [("en", 0.99), ("ru", 0.01)]  # the language candidates of every window
HEARD = []  # seconds of every window the language was detected in


class FakeModel:
    def __init__(self, *a, **kw):
        self.model = NS(is_multilingual=True)

    def detect_language(self, audio):
        HEARD.append(len(audio) / 16000)
        return PROBS[0][0], PROBS[0][1], list(PROBS)

    def transcribe(self, audio, **kw):
        assert kw["condition_on_previous_text"] is False and kw["language"] in ("en", "ru")
        info = NS(language=kw["language"], language_probability=1.0, duration_after_vad=len(audio) / 16000)
        return iter(LINES), info


def line(i, start, end, text, lp=-0.2, nsp=0.8, cr=1.2, prob=0.9):
    words = [NS(word=" " + w, start=start, end=end, probability=prob) for w in text.split()]
    return NS(id=i, start=start, end=end, text=" " + text, avg_logprob=lp, no_speech_prob=nsp,
              compression_ratio=cr, temperature=0.0, words=words)


fake = types.ModuleType("faster_whisper")
fake.WhisperModel = FakeModel
fake_utils = types.ModuleType("faster_whisper.utils")
fake_utils.download_model = lambda name, local_files_only=False: "/models/snapshots/0123456789abcdef"
sys.modules["faster_whisper"] = fake
sys.modules["faster_whisper.utils"] = fake_utils

from app import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def wav(seconds=2.0, amplitude=8000):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        n = int(16000 * seconds)
        w.writeframes(b"".join(struct.pack("<h", int(amplitude * math.sin(i * 0.05))) for i in range(n)))
    return b.getvalue()


@pytest.fixture()
def client():
    with TestClient(main.app) as c:
        for _ in range(100):
            if c.get("/readyz").status_code == 200:
                break
            time.sleep(0.05)
        yield c


def test_ready(client):
    r = client.get("/readyz").json()
    assert r["status"] == "ready" and r["model"] == main.MODEL and "weights 0123456789ab" in r["version"]
    assert client.get("/healthz").json() == {"status": "ok"}


def test_lyrics(client):
    LINES[:] = [line(1, 0.0, 0.9, "♪ hello there ♪"), line(2, 1.0, 1.9, "second line", prob=0.4),
                line(3, 1.9, 2.0, "Субтитры сделал DimaTorzok")]
    r = client.post("/v1/transcribe", content=wav())
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["available"] and j["language"] == "en" and j["language_probability"] == 0.99
    assert j["text"] == "hello there\nsecond line"
    assert j["duration"] == 2.0 and j["word_count"] == 4 and j["low_confidence_words"] == 0.5
    assert j["segments"][0]["words"][0] == {"word": "hello", "start": 0.0, "end": 0.9, "probability": 0.9}
    assert 0 < j["confidence"] < 1 and j["avg_logprob"] == -0.2 and j["speech_seconds"] is None
    assert [d["reason"] for d in j["dropped"]] == ["boilerplate"] and "words" not in j["dropped"][0]
    assert j["languages"][0] == {"language": "en", "probability": 0.99}

    # a given language has no probability; the guards can be switched off
    j = client.post("/v1/transcribe?language=ru&guard=false&word_timestamps=false", content=wav()).json()
    assert j["language"] == "ru" and j["language_probability"] is None and j["languages"] == []
    assert len(j["segments"]) == 3 and not j["dropped"] and "words" not in j["segments"][0]


def test_no_lyrics(client):
    # only hallucinations: nothing is available and no language is claimed
    LINES[:] = [line(1, 0.5, 0.6, "Thank you.", lp=-0.7, prob=0.5), line(2, 1.0, 1.5, "[Music]")]
    j = client.post("/v1/transcribe", content=wav()).json()
    assert j["available"] is False and j["text"] == "" and j["language"] is None and j["confidence"] is None
    assert j["segments"] == [] and len(j["dropped"]) == 2 and j["word_count"] == 0

    LINES[:] = [line(1, 0.0, 1.0, "never decoded")]
    j = client.post("/v1/transcribe", content=wav(amplitude=0)).json()
    assert j["available"] is False and j["warnings"] == ["the audio is silent"]


def parts(*pieces):
    """A wav of (seconds, amplitude) pieces."""
    import numpy as np

    data = np.concatenate([(a * np.sin(np.arange(int(16000 * s)) * 0.05)).astype("<i2") for s, a in pieces])
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(data.tobytes())
    return b.getvalue()


def test_language(client):
    # the language without a transcription: the model is never asked for text
    LINES[:] = [line(1, 0.0, 1.0, "never decoded")]
    HEARD[:] = []
    r = client.post("/v1/language", content=wav())
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["available"] and j["language"] == "en" and j["language_probability"] == 0.99
    assert j["languages"] == [{"language": "en", "probability": 0.99}, {"language": "ru", "probability": 0.01}]
    assert j["windows"] == [{"start": 0.0, "end": 2.0, "language": "en", "probability": 0.99}]
    assert j["duration"] == 2.0 and j["signal_seconds"] is None and j["warnings"] == [] and j["model"] == main.MODEL
    assert "text" not in j and "segments" not in j and j["processing_ms"] >= 0 and HEARD == [2.0]

    # the loudest windows first, three by default and as many as asked
    track = parts((30, 2000), (30, 8000), (30, 6000), (10, 4000))
    j = client.post("/v1/language", content=track).json()
    assert [(w["start"], w["end"]) for w in j["windows"]] == [(30.0, 60.0), (60.0, 90.0), (90.0, 100.0)]
    j = client.post("/v1/language?segments=1", content=track).json()
    assert [(w["start"], w["end"]) for w in j["windows"]] == [(30.0, 60.0)] and j["available"]
    assert len(client.post("/v1/language?segments=12", content=track).json()["windows"]) == 4
    assert client.post("/v1/language?segments=0", content=track).status_code == 422
    assert client.post("/v1/language?segments=13", content=track).status_code == 422


def test_language_not_claimed(client):
    # music without a voice: a low, spread out answer is not a language
    PROBS[:] = [("en", 0.31), ("jw", 0.12)]
    j = client.post("/v1/language", content=wav()).json()
    assert j["available"] is False and j["language"] is None and j["language_probability"] is None
    assert j["languages"][0] == {"language": "en", "probability": 0.31} and len(j["windows"]) == 1
    assert j["warnings"] == ["the language detection is not confident"]
    PROBS[:] = [("en", 0.99), ("ru", 0.01)]

    # a vocals stem: the silent windows are not listened to
    HEARD[:] = []
    j = client.post("/v1/language", content=parts((30, 0), (30, 8000), (30, 0))).json()
    assert j["available"] and [(w["start"], w["end"]) for w in j["windows"]] == [(30.0, 60.0)] and HEARD == [30.0]
    assert 30 <= j["signal_seconds"] <= 32

    # silence: the model is not asked
    HEARD[:] = []
    j = client.post("/v1/language", content=wav(amplitude=0)).json()
    assert j["available"] is False and j["warnings"] == ["the audio is silent"] and j["windows"] == [] and HEARD == []

    # an English only model detects nothing
    main.state.model.model.is_multilingual = False
    j = client.post("/v1/language", content=wav()).json()
    assert j["available"] and j["language"] == "en" and j["language_probability"] is None and j["windows"] == []
    assert "English only" in j["warnings"][0] and HEARD == []
    main.state.model.model.is_multilingual = True


def test_language_errors(client):
    def code(r):
        return r.status_code, r.json()["error"]["code"]

    assert code(client.post("/v1/language", content=b"junk")) == (422, "invalid_audio")
    assert code(client.post("/v1/language", content=b"")) == (400, "bad_request")
    assert code(client.post("/v1/language", content=wav(0.5))) == (422, "too_short")
    assert code(client.post("/v1/language", content=wav(), headers={"content-type": "multipart/form-data"})) == (415, "bad_request")

    main.API_KEY = "secret"
    assert code(client.post("/v1/language", content=wav())) == (401, "unauthorized")
    main.API_KEY = ""

    model, main.state.model = main.state.model, None
    assert code(client.post("/v1/language", content=wav())) == (503, "not_ready")
    main.state.model = model


def test_errors(client):
    LINES[:] = []

    def code(r):
        return r.status_code, r.json()["error"]["code"]

    assert code(client.post("/v1/transcribe", content=b"junk")) == (422, "invalid_audio")
    assert code(client.post("/v1/transcribe", content=b"")) == (400, "bad_request")
    assert code(client.post("/v1/transcribe", content=wav(0.5))) == (422, "too_short")
    assert client.post("/v1/transcribe?language=english", content=wav()).status_code == 422
    assert code(client.post("/v1/transcribe", content=wav(), headers={"content-type": "multipart/form-data"})) == (415, "bad_request")

    main.MAX_BYTES, old = 10, main.MAX_BYTES
    assert code(client.post("/v1/transcribe", content=wav())) == (413, "too_large")
    main.MAX_BYTES = old

    main.API_KEY = "secret"
    assert code(client.post("/v1/transcribe", content=wav())) == (401, "unauthorized")
    assert client.post("/v1/transcribe", content=wav(), headers={"Authorization": "Bearer secret"}).status_code == 200
    main.API_KEY = ""


def test_not_ready(client):
    model, main.state.model = main.state.model, None
    r = client.get("/readyz")
    assert r.status_code == 503 and r.json()["error"]["code"] == "not_ready"
    r = client.post("/v1/transcribe", content=wav())
    assert r.status_code == 503 and r.json()["error"]["code"] == "not_ready"
    main.state.error = "RuntimeError: no weights"
    assert client.get("/readyz").json()["error"]["code"] == "model_unavailable"
    main.state.model, main.state.error = model, ""

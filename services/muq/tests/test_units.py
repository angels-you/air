"""Unit tests of the parts that need no weights: windows, label parsing,
normalization and the http error answers before the models are loaded."""

import json

import numpy as np
import pytest

from app import engine, main, weights


def test_windows():
    """Consecutive windows; a tail under the minimum is dropped unless alone."""
    assert engine.windows(100, 40, 10) == [(0, 40), (40, 80), (80, 100)]
    assert engine.windows(85, 40, 10) == [(0, 40), (40, 80)]
    assert engine.windows(5, 40, 10) == [(0, 5)]
    assert engine.windows(80, 40, 10) == [(0, 40), (40, 80)]


def test_unit():
    """Unit vectors; NaN and zero are refused, never repaired."""
    v = engine.unit(np.array([3.0, 4.0]))
    assert v.dtype == np.float32 and np.allclose(v, [0.6, 0.8])

    with pytest.raises(engine.BadOutput):
        engine.unit(np.array([np.nan, 1.0]))
    with pytest.raises(engine.BadOutput):
        engine.unit(np.zeros(4))


def test_read_labels():
    """Label sets of a request."""
    raw = json.dumps({"genres": [{"label": "pop", "prompt": "pop music"}, {"label": "pop"}, {"label": "dream_pop"}, "rock"], "moods": []})
    sets = main.read_labels(raw)
    assert sets == {"genres": [("pop", "pop music"), ("dream_pop", "dream pop"), ("rock", "rock")]}
    assert main.read_labels("") == {}
    assert len(main.labels_hash(sets)) == 64
    assert main.labels_hash(sets) != main.labels_hash({"genres": [("pop", "pop")]})

    for bad in ("not json", "[1]", '{"genres": 1}', '{"genres": [1]}', json.dumps({"g": [{"label": "x", "prompt": "p" * 300}]})):
        with pytest.raises(main.Fail) as e:
            main.read_labels(bad)
        assert e.value.status == 422


def test_top():
    """Best first, k <= 0 keeps all."""
    pairs = [{"label": "a", "score": 0.1}, {"label": "b", "score": 0.3}, {"label": "c", "score": 0.2}]
    assert [p["label"] for p in main.top(pairs, 2)] == ["b", "c"]
    assert len(main.top(pairs, 0)) == 3


def test_missing(tmp_path):
    """Missing weight files are named."""
    lost = weights.missing(str(tmp_path), ["muq"])
    assert len(lost) == 2 and lost[0].endswith("muq-large-msd-iter/config.json")

    d = tmp_path / "muq-large-msd-iter"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_text("x")
    assert weights.missing(str(tmp_path), ["muq"]) == []


def test_not_ready(monkeypatch):
    """Without models: healthz is up, readyz and analyze answer 503 as json."""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "load", lambda: None)
    monkeypatch.setattr(main.S, "engine", None)
    with TestClient(main.app) as c:
        assert c.get("/healthz").status_code == 200

        r = c.get("/readyz")
        assert r.status_code == 503 and r.json()["code"] == "not_ready"

        r = c.post("/v1/analyze", files={"file": ("a.wav", b"x")})
        assert r.status_code == 503 and r.json()["code"] == "not_ready"

        r = c.post("/v1/analyze")
        assert r.status_code == 422 and r.json()["code"] == "invalid_request"

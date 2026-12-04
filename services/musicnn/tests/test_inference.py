"""The front end, the real checkpoints and the HTTP API: needs TensorFlow,
the musicnn package with its weights and ffmpeg. Uses synthetic audio only."""
import io
import wave

import numpy as np
import pytest

from app import inference
from app.inference import FRAMES, MIN_SAMPLES, SR, preprocess


def tone(seconds, freq=440.0):
    """A quiet sine."""
    return (0.1 * np.sin(2 * np.pi * freq * np.arange(int(SR * seconds)) / SR)).astype(np.float32)


def test_window_is_three_seconds():
    assert FRAMES == 187
    assert MIN_SAMPLES == 186 * 256


def test_preprocess_windows_do_not_overlap_and_drop_the_tail():
    patches, starts = preprocess(tone(10))
    assert patches.shape == (3, 187, 96)
    assert patches.dtype == np.float32
    assert starts == [0.0, 2.992, 5.984]
    assert np.isfinite(patches).all() and patches.min() >= 0


def test_preprocess_too_short():
    with pytest.raises(ValueError):
        preprocess(tone(1))


def test_preprocess_loud_audio_is_finite():
    patches, _ = preprocess(np.sign(tone(4)).astype(np.float32))
    assert np.isfinite(patches).all()


@pytest.fixture(scope="module")
def client():
    """The flask app with both models loaded once."""
    from app import server

    return server.app.test_client()


def wav(audio):
    """16 bit wav bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SR)
        output.writeframes((audio * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def test_health_and_models(client):
    h = client.get("/healthz").get_json()
    assert h["status"] == "ok" and h["ready"] is True
    assert set(h["models"]) == {"MSD_musicnn", "MTT_musicnn"}
    models = client.get("/v1/models").get_json()["models"]
    assert all(len(m["labels"]) == 50 and m["embedding_dim"] == 200 for m in models)


def test_analyze(client):
    r = client.post("/v1/analyze?taggram=true", data=wav(tone(7)))
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["windows"] == 2 and body["window_starts_seconds"] == [0.0, 2.992]
    assert body["duration_seconds"] == 7.0 and body["analyzed_seconds"] == 5.984
    assert [m["model"] for m in body["models"]] == ["MSD_musicnn", "MTT_musicnn"]
    for m in body["models"]:
        assert m["score_type"] == "sigmoid_tag_activation"
        assert len(m["tags"]) == 50
        assert all(0 <= t["min"] <= t["mean"] <= t["max"] <= 1 for t in m["tags"])
        assert m["embedding_dim"] == 200 and m["embedding_normalized"] is True
        assert abs(np.linalg.norm(m["embedding"]) - 1) < 1e-4
        assert np.asarray(m["taggram"]).shape == (2, 50)
        means = np.asarray(m["taggram"]).mean(axis=0)
        assert np.allclose(means, [t["mean"] for t in m["tags"]], atol=1e-3)


def test_analyze_one_model_without_embeddings(client):
    body = client.post("/v1/analyze?models=MTT_musicnn&embeddings=false", data=wav(tone(4))).get_json()
    assert len(body["models"]) == 1 and "embedding" not in body["models"][0]
    assert body["window_starts_seconds"] is None


def test_analyze_errors(client):
    r = client.post("/v1/analyze", data=wav(tone(1)))
    assert r.status_code == 422 and r.get_json()["code"] == "too_short"
    r = client.post("/v1/analyze", data=b"not audio")
    assert r.status_code == 422 and r.get_json()["code"] == "invalid_audio"
    r = client.post("/v1/analyze", data=b"")
    assert r.status_code == 400
    r = client.post("/v1/analyze?models=MSD_vgg", data=wav(tone(4)))
    assert r.status_code == 400 and r.get_json()["code"] == "bad_request"


def test_matches_upstream_extractor(tmp_path):
    """The service numbers are the ones of musicnn.extractor.extractor."""
    extractor = pytest.importorskip("musicnn.extractor")
    rng = np.random.default_rng(7)
    audio = (tone(9, 220) + 0.05 * rng.standard_normal(SR * 9)).astype(np.float32)
    path = tmp_path / "clip.wav"
    path.write_bytes(wav(audio))

    import librosa

    decoded, _ = librosa.load(str(path), sr=SR)
    patches, _ = preprocess(decoded)
    for name in ("MSD_musicnn", "MTT_musicnn"):
        taggram, labels, features = extractor.extractor(str(path), model=name, extract_features=True)
        model = inference.Model(name)
        try:
            scores, penultimate = model.run(patches)
        finally:
            model.close()
        assert labels == model.labels
        assert np.allclose(scores, taggram, atol=1e-4)
        # upstream bug: features["penultimate"] repeats the row of the first window for
        # every window (its other layers and the taggram are per window), so only the
        # first row can be compared
        assert np.allclose(penultimate[0], features["penultimate"][0], atol=1e-3)
        assert not np.allclose(penultimate[1], penultimate[0], atol=1e-3)

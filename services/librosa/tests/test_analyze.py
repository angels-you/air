"""Tests on synthetic signals: no music files are needed.

Run from services/librosa: python -m pytest tests
"""

import json
import math
import os
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyze  # noqa: E402

SR = analyze.SR


def song(seconds=20.0, bpm=120.0, notes=(57, 60, 64)):
    """A chord of sines (A minor by default) with a click on every beat."""

    t = np.arange(int(seconds * SR)) / SR
    y = np.zeros_like(t)
    for midi in notes:
        y += 0.15 * np.sin(2 * np.pi * 440.0 * 2 ** ((midi - 69) / 12) * t)
    click = np.exp(-np.arange(int(0.03 * SR)) / (0.005 * SR)) * np.random.default_rng(0).standard_normal(int(0.03 * SR))
    for beat in np.arange(0.25, seconds - 0.1, 60.0 / bpm):
        i = int(beat * SR)
        y[i:i + len(click)] += 0.6 * click
    return y.astype(np.float32)


def finite(value):
    """Every number of the answer is finite."""

    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    return True


def test_song():
    features, data, warnings = analyze.compute(song())

    assert features["bpm"] == pytest.approx(120, abs=0.5)
    assert features["bpm_tempogram"] == pytest.approx(120, rel=0.04) and features["bpm_refined"] is False
    assert features["key"] == "A" and features["scale"] == "minor"
    assert 0 < features["key_confidence"] <= 1
    assert abs(features["tuning_cents"]) < 15
    assert features["beats_count"] == len(data["beats"]) > 30
    assert data["beats"] == sorted(data["beats"]) and data["beats"][-1] <= 20
    assert features["beat_interval_mean"] == pytest.approx(0.5, abs=0.03)
    assert features["beat_regularity"] > 0.9
    assert len(features["mfcc_mean"]) == analyze.N_MFCC == len(features["mfcc_std"])
    assert len(features["chroma_mean"]) == 12 and len(features["tonnetz_mean"]) == 6
    assert len(features["spectral_contrast_db"]) == 7
    assert 0 < features["spectral_centroid_hz"] < SR / 2
    assert features["harmonic_ratio"] + features["percussive_ratio"] == pytest.approx(1, abs=1e-3)
    assert features["band_energy_low"] + features["band_energy_mid"] + features["band_energy_high"] == pytest.approx(1, abs=1e-3)
    assert data["tonal_candidates"][0] == {"tonic": "A", "scale": "minor", "correlation": features["key_confidence"]}
    assert len(data["energy_curve"]["rms_db"]) == len(data["tempo_curve"]["bpm"]) == 4
    assert any(abs(c["bpm"] - 120) < 5 for c in data["tempo_candidates"])
    assert finite(features) and finite(data)
    json.dumps({"features": features, "data": data}, allow_nan=False)


def test_silence():
    features, data, warnings = analyze.compute(np.zeros(SR * 5, dtype=np.float32))

    for k in ("bpm", "key", "scale", "key_confidence", "tuning_cents", "chroma_mean", "beats_count", "onset_rate", "rms_dynamic_range_db", "crest_factor_db", "harmonic_ratio", "spectral_centroid_hz", "spectral_flatness", "mfcc_mean", "zero_crossing_rate"):
        assert features[k] is None, k
    assert data["beats"] == [] and features["rms_mean"] == 0
    assert any("silent" in w for w in warnings)
    json.dumps({"features": features, "data": data}, allow_nan=False)


def test_curves_are_bounded():
    size, wins = analyze.windows(int(1800 * SR / analyze.HOP))
    assert len(wins) <= analyze.CURVE_POINTS + 1 and size >= 29


def test_key_profiles():
    assert analyze.estimate_key(analyze.MAJOR_PROFILE)[:2] == ("C", "major")
    assert analyze.estimate_key(np.roll(analyze.MINOR_PROFILE, 4))[:2] == ("E", "minor")
    assert analyze.estimate_key(np.ones(12)) == (None, None, None)


def test_decode(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.stack([song(3.0), song(3.0)], axis=1), 44100)
    y = analyze.decode(path)
    assert y.ndim == 1 and abs(len(y) / SR - 3.0 * SR / 44100) < 0.01

    short = tmp_path / "short.wav"
    sf.write(short, song(0.4), SR)
    with pytest.raises(analyze.AudioError) as e:
        analyze.decode(short)
    assert e.value.code == "too_short"

    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(analyze.AudioError) as e:
        analyze.decode(bad)
    assert e.value.code == "invalid_audio"

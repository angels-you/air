"""Decoding of uploads: needs ffmpeg in PATH, no model."""
import wave

import numpy as np
import pytest

from app.audio import AudioError, decode


def write(path, samples, rate=16000, channels=1):
    """A silent 16 bit wav."""
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(np.zeros(samples * channels, dtype="<i2").tobytes())


def test_decode_resamples_to_mono_16k(tmp_path):
    path = tmp_path / "audio.upload"
    write(path, 44100 * 2, rate=44100, channels=2)
    audio = decode(path, 10)
    assert audio.dtype == np.float32
    assert abs(len(audio) - 32000) <= 2


def test_too_long(tmp_path):
    path = tmp_path / "audio.upload"
    write(path, 32000)
    with pytest.raises(AudioError) as exc:
        decode(path, 1)
    assert exc.value.code == "invalid_audio"


def test_too_short(tmp_path):
    path = tmp_path / "audio.upload"
    write(path, 16000)
    with pytest.raises(AudioError) as exc:
        decode(path, 10, min_samples=47616)
    assert exc.value.code == "too_short"


def test_not_audio(tmp_path):
    path = tmp_path / "bad"
    path.write_bytes(b"not audio")
    with pytest.raises(AudioError) as exc:
        decode(path, 3)
    assert exc.value.code == "invalid_audio"

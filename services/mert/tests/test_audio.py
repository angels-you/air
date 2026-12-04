"""Tests of decoding and windowing; they need ffmpeg and numpy, not the model."""

import subprocess

import pytest

from app.audio import RATE, TooShort, decode, groups, windows


def tone(path, seconds):
    """A sine wave file."""
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'sine=frequency=440:duration={seconds}', str(path)], check=True)
    return str(path)


def test_windows_cover_everything():
    size = 5 * 60 * RATE + 12345
    bounds = list(windows(size, 5 * RATE))
    assert bounds[0][0] == 0 and bounds[-1][1] == size
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))


def test_short_tail_joins_the_last_window():
    assert list(windows(5 * RATE + 5, 5 * RATE)) == [(0, 5 * RATE + 5)]
    assert list(windows(6 * RATE, 5 * RATE)) == [(0, 5 * RATE), (5 * RATE, 6 * RATE)]
    assert list(windows(3 * RATE, 5 * RATE)) == [(0, 3 * RATE)]


def test_groups_are_bounded():
    assert groups(66, 6, 64) == [(i, min(i + 6, 66)) for i in range(0, 66, 6)]
    many = groups(1000, 1, 64)
    assert len(many) <= 64 and many[0][0] == 0 and many[-1][1] == 1000
    assert groups(3, 0, 64) == [(0, 1), (1, 2), (2, 3)]


def test_decode(tmp_path):
    path = tone(tmp_path / 'tone.wav', 2)
    assert len(decode(path, 3, 10)) == 2 * RATE
    with pytest.raises(ValueError):
        decode(path, 1, 10)


def test_decode_too_short(tmp_path):
    with pytest.raises(TooShort):
        decode(tone(tmp_path / 'short.wav', 0.4), 3, 10)


def test_decode_garbage(tmp_path):
    path = tmp_path / 'noise.bin'
    path.write_bytes(b'not audio at all' * 100)
    with pytest.raises(ValueError):
        decode(str(path), 3, 10)

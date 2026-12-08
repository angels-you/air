"""Tests on synthetic signals: no music files are needed.

Run from services/condense: python -m pytest tests
"""

import json
import math
import os
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import condense  # noqa: E402

SR = condense.SR
BPM = 120.0
BEAT = 60.0 / BPM

# Progressions of eight bars, one triad (MIDI notes) per bar: no four bars
# of one are the four bars of another.
VERSE = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62), (50, 53, 57), (58, 62, 65), (52, 56, 59), (57, 61, 64)]
CHORUS = [(48, 52, 55), (55, 59, 62), (57, 60, 64), (52, 55, 59), (53, 57, 60), (50, 54, 57), (55, 59, 62), (52, 56, 59)]
BRIDGE = [(51, 55, 58), (56, 60, 63), (49, 53, 56), (54, 58, 61), (59, 63, 66), (51, 54, 58), (56, 59, 63), (49, 52, 56)]


def hit(seconds, decay, rng=None, freq=None):
    """A decaying burst: noise (a hat, a snare) or a sine (a kick)."""

    n = int(seconds * SR)
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * freq * t) if freq else rng.standard_normal(n)
    return body * np.exp(-t / decay)


def section(chords, timbre="soft", level=1.0, drums="straight", seed=1):
    """Eight bars of 4/4 at 120 bpm: a chord per bar and a drum pattern.

    timbre: soft (near sines) or bright (eight harmonics and hiss).
    drums: straight (kick on every beat, hat between) or broken (kick on
    one and the and of two, hats in sixteenths).
    """

    rng = np.random.default_rng(seed)
    bar = int(4 * BEAT * SR)
    t = np.arange(bar) / SR
    y = np.zeros(bar * len(chords))

    for i, chord in enumerate(chords):
        pad = np.zeros(bar)
        for midi in chord:
            f = 440.0 * 2 ** ((midi - 69) / 12)
            if timbre == "soft":
                pad += np.sin(2 * np.pi * f * t) + 0.2 * np.sin(2 * np.pi * 2 * f * t)
            else:
                pad += sum(np.sin(2 * np.pi * h * f * t) / h ** 0.5 for h in range(1, 9))
        if timbre != "soft":
            pad += 0.6 * rng.standard_normal(bar)
        y[i * bar:(i + 1) * bar] += 0.08 * pad

    kick = 0.7 * hit(0.12, 0.03, freq=60.0)
    hat = 0.25 * hit(0.04, 0.008, rng=np.random.default_rng(7))
    beats = len(chords) * 4
    if drums == "straight":
        kicks = [b * BEAT for b in range(beats)]
        hats = [(b + 0.5) * BEAT for b in range(beats)]
    else:
        kicks = [b * BEAT for b in range(0, beats, 4)] + [(b + 1.5) * BEAT for b in range(0, beats, 4)]
        hats = [(b + q / 4) * BEAT for b in range(beats) for q in range(4)]
    for times, sound in ((kicks, kick), (hats, hat)):
        for at in times:
            a = int(at * SR)
            n = min(len(sound), len(y) - a)
            y[a:a + n] += sound[:n]

    return level * y


def join(*parts):
    """Sections one after another."""

    return np.concatenate(parts).astype(np.float32)


def valid(r):
    """The invariants of client.Result.Valid, the totals and the numbers."""

    d = r["duration"]
    assert d > 0 and r["segments"]
    end = 0.0
    for s in r["segments"]:
        assert 0 <= s["start"] < s["end"] <= d + 0.001
        assert s["start"] >= end - 0.001
        assert s["repeats"] >= 1 and s["covers"] >= s["end"] - s["start"] - 0.002
        end = s["end"]
    assert sorted(s["rank"] for s in r["segments"]) == list(range(1, len(r["segments"]) + 1))

    kept = sum(s["end"] - s["start"] for s in r["segments"])
    assert r["condensed_seconds"] == pytest.approx(kept, abs=0.01)
    assert r["ratio"] == pytest.approx(kept / d, abs=0.001) and 0 < r["ratio"] <= 1
    assert sum(s["covers"] for s in r["segments"]) == pytest.approx(d, abs=0.05)

    ids = [g["id"] for g in r["groups"]]
    assert ids == list(range(1, len(ids) + 1))
    for g in r["groups"]:
        assert g["repeats"] == len(g["members"]) >= 1 and 0 <= g["similarity"] <= 1
        assert g["seconds"] == pytest.approx(sum(m["end"] - m["start"] for m in g["members"]), abs=0.01)
    assert sum(g["seconds"] for g in r["groups"]) == pytest.approx(d, abs=0.05)
    assert {s["group"] for s in r["segments"]} == set(ids)

    # every second of the track is in exactly one occurrence of one group
    members = sorted((m["start"], m["end"]) for g in r["groups"] for m in g["members"])
    assert members[0][0] == 0 and members[-1][1] == pytest.approx(d, abs=0.002)
    assert all(a[1] == pytest.approx(b[0], abs=0.002) for a, b in zip(members[:-1], members[1:]))

    # the first by rank stands for the most
    first = min(r["segments"], key=lambda s: s["rank"])
    assert first["covers"] == max(s["covers"] for s in r["segments"])

    json.dumps(r, allow_nan=False)
    return kept


def kept_of(r, a, b):
    """Seconds of a..b that are kept."""

    return sum(max(0.0, min(b, s["end"]) - max(a, s["start"])) for s in r["segments"])


def test_song_form():
    """Verse chorus verse chorus bridge chorus: every part is kept once."""

    y = join(section(VERSE), section(CHORUS, "bright"), section(VERSE), section(CHORUS, "bright"), section(BRIDGE, "bright", drums="broken"), section(CHORUS, "bright"))
    r = condense.compute(y)
    kept = valid(r)

    assert r["duration"] == pytest.approx(96.0, abs=0.01)
    assert r["tempo"] == pytest.approx(120, rel=0.04)
    assert kept == pytest.approx(48.0, abs=4.0) and r["ratio"] == pytest.approx(0.5, abs=0.05)

    # the bridge sounds once and stays whole
    assert kept_of(r, 64.0, 80.0) == pytest.approx(16.0, abs=1.0)

    # one verse and one chorus stay, the chorus stands for three
    assert sum(kept_of(r, a, a + 16.0) for a in (0.0, 32.0)) == pytest.approx(16.0, abs=2.0)
    assert sum(kept_of(r, a, a + 16.0) for a in (16.0, 48.0, 80.0)) == pytest.approx(16.0, abs=2.0)
    assert sorted(g["repeats"] for g in r["groups"]) == [1, 2, 3]
    chorus = max(r["groups"], key=lambda g: g["repeats"])
    assert chorus["similarity"] > 0.9 and chorus["seconds"] == pytest.approx(48.0, abs=3.0)
    first = min(r["segments"], key=lambda s: s["rank"])
    assert first["group"] == chorus["id"] and first["covers"] == pytest.approx(48.0, abs=3.0)

    # cuts are a whole number of beats apart (the tracker may count from the off-beat)
    cuts = [s["start"] for s in r["segments"] if s["start"] > 0] + [s["end"] for s in r["segments"] if s["end"] < 95.9]
    for cut in cuts:
        assert (cut - cuts[0]) / BEAT == pytest.approx(round((cut - cuts[0]) / BEAT), abs=0.1)

    # few joins: the bridge and the last chorus are one stretch
    stretches = sum(1 for i, s in enumerate(r["segments"]) if i == 0 or r["segments"][i - 1]["end"] != s["start"])
    assert stretches <= 2


def test_same_part_twice():
    """The control of the vetoes below: a part played twice is kept once."""

    r = condense.compute(join(section(VERSE), section(VERSE)), min_keep_seconds=0)
    assert valid(r) == pytest.approx(16.0, abs=2.0)
    assert [g["repeats"] for g in r["groups"]] == [2]


@pytest.mark.parametrize("other", [
    {"timbre": "bright"},  # same chords and drums, another sound
    {"level": 0.4},  # the same take 8 dB down
    {"drums": "broken"},  # same chords and sound, another rhythm
])
def test_one_feature_vetoes(other):
    """Same chords are not enough: timbre, energy and rhythm must match too."""

    r = condense.compute(join(section(VERSE), section(VERSE, **other)), min_keep_seconds=0)
    assert valid(r) == pytest.approx(32.0, abs=0.01)
    assert r["ratio"] == 1 and len(r["segments"]) == 1
    assert any("nothing repeats" in w for w in r["warnings"])


def test_harmony_vetoes():
    """Same sound, drums and level with other chords is another part."""

    r = condense.compute(join(section(VERSE), section(BRIDGE)), min_keep_seconds=0)
    assert valid(r) == pytest.approx(32.0, abs=0.01)


def test_loop():
    """A four bar loop for two minutes condenses, but not under min_keep_seconds."""

    loop = section(VERSE[:4])
    y = join(*[loop] * 15)

    r = condense.compute(y)
    kept = valid(r)
    assert r["duration"] == pytest.approx(120.0, abs=0.01)
    assert 30.0 <= kept <= 40.0

    r = condense.compute(y, min_keep_seconds=0)
    assert valid(r) <= 16.5 and max(g["repeats"] for g in r["groups"]) >= 8

    r = condense.compute(y, min_keep_seconds=60)
    assert 60.0 <= valid(r) <= 70.0


def test_two_textures_of_a_loop():
    """The same loop with another sound is another texture: both stay."""

    soft, bright = section(VERSE[:4]), section(VERSE[:4], "bright")
    r = condense.compute(join(*[soft] * 5, *[bright] * 5), min_keep_seconds=0)
    valid(r)
    assert kept_of(r, 0.0, 40.0) >= 7.5 and kept_of(r, 40.0, 80.0) >= 7.5
    assert r["ratio"] < 0.5


def test_options():
    y = join(section(VERSE), section(CHORUS, "bright"), section(VERSE), section(CHORUS, "bright"))

    # nothing reaches a threshold of 1 on real numbers but an exact copy does here; a looser one keeps no more
    strict = condense.compute(y, threshold=0.95, min_keep_seconds=0)
    loose = condense.compute(y, threshold=0.6, min_keep_seconds=0)
    assert valid(loose) <= valid(strict) + 0.01
    assert strict["threshold"] == 0.95 and loose["threshold"] == 0.6

    r = condense.compute(y, block_seconds=12, min_keep_seconds=0)
    valid(r)
    assert r["block_seconds"] == pytest.approx(12.0, abs=0.5)

    # the whole track is the least to keep: nothing is cut
    r = condense.compute(y, min_keep_seconds=1000)
    assert valid(r) == pytest.approx(64.0, abs=0.01)


def test_deterministic():
    y = join(section(VERSE), section(CHORUS, "bright"), section(VERSE), section(CHORUS, "bright"), section(BRIDGE))
    a, b = condense.compute(y), condense.compute(y)
    a.pop("elapsed_ms"), b.pop("elapsed_ms")
    assert a == b


def test_short_track():
    """Under two blocks nothing is compared: one segment, never an error."""

    r = condense.compute(join(section(VERSE[:3])))
    assert valid(r) == pytest.approx(6.0, abs=0.01)
    assert r["ratio"] == 1 and r["segments"] == [{"start": 0.0, "end": 6.0, "group": 1, "rank": 1, "repeats": 1, "covers": 6.0}]
    assert any("too short" in w for w in r["warnings"])

    r = condense.compute(np.ones(SR + 100, dtype=np.float32) * 0.1)
    assert valid(r) == pytest.approx(r["duration"], abs=0.001)


def test_silence():
    r = condense.compute(np.zeros(SR * 60, dtype=np.float32))
    assert valid(r) == pytest.approx(60.0, abs=0.01)
    assert r["tempo"] is None and any("silent" in w for w in r["warnings"])


def test_no_beat():
    """A drone has no beat: a fixed grid, no tempo and a warning."""

    t = np.arange(SR * 90) / SR
    drone = sum(np.sin(2 * np.pi * f * t + np.sin(2 * np.pi * 0.05 * k * t)) for k, f in enumerate((110.0, 164.8, 220.0), 1))
    r = condense.compute((0.1 * drone).astype(np.float32))
    kept = valid(r)

    assert r["tempo"] is None and any("no steady beat" in w for w in r["warnings"])
    assert 30.0 <= kept <= 90.0
    for s in r["segments"][1:]:
        assert s["start"] / condense.GRID_SECONDS == pytest.approx(round(s["start"] / condense.GRID_SECONDS), abs=0.06)


def test_tempo_change():
    """Two tempos have no even grid: the tracked beats are used and the cut list holds."""

    slow = section(VERSE)
    fast = np.interp(np.arange(0, len(slow), 1.19), np.arange(len(slow)), slow)  # the same part 19% faster and higher
    r = condense.compute(join(slow, slow, fast, fast), min_keep_seconds=0)
    kept = valid(r)

    assert r["tempo"] is not None and not any("no steady beat" in w for w in r["warnings"])
    assert kept < 0.8 * r["duration"]
    assert kept_of(r, 0.0, 32.0) >= 8.0 and kept_of(r, 32.0, r["duration"]) >= 8.0


def test_noise_with_a_silent_gap():
    """Noise, silence, noise: no NaN from the silent part."""

    rng = np.random.default_rng(3)
    noise = 0.1 * rng.standard_normal(SR * 30)
    r = condense.compute(join(noise, np.zeros(SR * 30), noise))
    valid(r)


def test_timeout():
    with pytest.raises(condense.AudioError) as e:
        condense.compute(join(section(VERSE), section(VERSE)), deadline=condense.Deadline(-1))
    assert e.value.code == "timeout"


def test_diag_sum():
    rng = np.random.default_rng(0)
    a = rng.random((9, 9))
    got = condense.diag_sum(a, 3)
    assert got.shape == (7, 7)
    assert got[2, 5] == pytest.approx(a[2, 5] + a[3, 6] + a[4, 7])
    assert got[6, 0] == pytest.approx(a[6, 0] + a[7, 1] + a[8, 2])


def test_scan_keeps_the_source():
    """A dropped stretch repeats a kept one, never another dropped one."""

    n, block = 40, 4
    match = np.zeros((n, n), dtype=np.float32)
    for a, b in ((0, 10), (10, 20), (0, 20)):  # 0..10 sounds again at 10 and at 20
        for k in range(10):
            match[a + k, b + k] = match[b + k, a + k] = 0.9

    keep, source = condense.scan(match, 0.7, block, 2)
    assert keep[:10].all() and not keep[10:30].any() and keep[30:].all()
    assert list(source[10:20]) == list(range(10)) and list(source[20:30]) == list(range(10))


def test_many_units_are_merged(monkeypatch):
    """More beats than MAX_UNITS: the units are merged, the answer holds."""

    monkeypatch.setattr(condense, "MAX_UNITS", 60)
    y = join(section(VERSE), section(CHORUS, "bright"), section(VERSE), section(CHORUS, "bright"))
    u = condense.Units(y, condense.Deadline())
    assert u.count == 32 and u.step == pytest.approx(2.0, abs=0.01)  # 128 beats merged in pairs twice
    valid(condense.compute(y, min_keep_seconds=0))


def test_decode(tmp_path):
    path = tmp_path / "a.wav"
    y = section(VERSE[:2])
    sf.write(path, np.stack([y, y], axis=1), 44100)
    out = condense.decode(path)
    assert out.ndim == 1 and abs(len(out) / SR - len(y) / 44100) < 0.01

    short = tmp_path / "short.wav"
    sf.write(short, y[:SR // 3], SR)
    with pytest.raises(condense.AudioError) as e:
        condense.decode(short)
    assert e.value.code == "too_short"

    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(condense.AudioError) as e:
        condense.decode(bad)
    assert e.value.code == "invalid_audio"


def test_condense_file(tmp_path):
    path = tmp_path / "song.wav"
    sf.write(path, join(section(VERSE), section(VERSE), section(CHORUS, "bright")), SR)
    r = condense.condense(path, min_keep_seconds=0)
    assert valid(r) == pytest.approx(32.0, abs=2.0)
    assert r["engine"] == "condense" and r["version"] == condense.VERSION and r["elapsed_ms"] >= 0
    assert all(math.isfinite(s["covers"]) for s in r["segments"])

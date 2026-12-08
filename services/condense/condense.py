"""condense: the cut list of a shorter version of a track.

Parts that repeat (a second chorus, a looped phrase) are found and one
occurrence of each is kept; parts that sound only once stay. The answer
is times only: the caller cuts the audio from the original.

The audio is decoded by ffmpeg to 22050 Hz mono and described per beat
by four independent features:

  harmony  chroma of the beat
  timbre   MFCC 1..12 of the beat (the shape of the spectrum, not its level)
  rhythm   onset strength in three bands, four steps per beat
  energy   level of the beat, dB

Two sequences of beats (block_seconds long, any offset, tempo aligned
because the frames are beats) are a repeat when the LEAST of the four
similarities reaches the threshold: the same chords with another
arrangement, or a quiet and a full take of one chorus, are not repeats.
The similarities are in [0, 1] but are not probabilities.

Steps: Units (the beat grid and the features), Likeness (the four
similarities of every pair of blocks, the least of them per pair of
beats), scan (in time order, what repeats a kept earlier stretch is
dropped), tidy (no short pieces), atoms and group (the kept stretches
cut into parts, each with its occurrences), choose (which occurrence
stays), fill (the least to keep), cut_list (the answer).

Unknown values are None (JSON null), never 0.
"""

import argparse
import json
import math
import os
import subprocess
import tempfile
import time

import librosa
import numpy as np
import scipy.fft
import scipy.signal
import soundfile as sf

VERSION = "1.0.0"

SR = 22050
HOP = 512
N_FFT = 2048
N_MELS = 64
N_MFCC = 13  # coefficient 0 (the level) is left to the energy feature
CHUNK = 4096  # frames of one STFT pass, bounds the memory
TEMPOGRAM_WIN = 384  # frames, about 8.9 s, the window of librosa
MIN_SECONDS = 1.0
MAX_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS", "1800"))
FFMPEG = os.getenv("FFMPEG_PATH", "ffmpeg")
FFMPEG_TIMEOUT = int(os.getenv("FFMPEG_TIMEOUT", "120"))
TIMEOUT = float(os.getenv("CONDENSE_TIMEOUT", "300"))

# Defaults and limits of the options of a request.
BLOCK_SECONDS = float(os.getenv("CONDENSE_BLOCK_SECONDS", "8"))
THRESHOLD = float(os.getenv("CONDENSE_THRESHOLD", "0.7"))
MIN_KEEP_SECONDS = float(os.getenv("CONDENSE_MIN_KEEP_SECONDS", "30"))
BLOCK_RANGE = (5.0, 15.0)

# Below this RMS the whole signal is treated as silence.
SILENCE_RMS = 1e-4

# Beats quieter than this under the loudest beat carry no harmony.
QUIET_DB = 60.0

# A beat grid needs this many beats and this pulse (autocorrelation of
# the onset envelope at the beat period, 0..1); else a fixed grid is used.
MIN_BEATS = 8
MIN_PULSE = 0.08
MIN_ATTACK = 0.5  # dB, mean rise of the mel spectrum on the beats: under it nothing is struck
GRID_SECONDS = 0.5

# An even grid of one tempo replaces the tracked beats when the onsets
# keep to its phase all along the track. The tempo is searched within
# FOLD_RANGE of the tracked one, in steps that drift FOLD_DRIFT of a beat
# over the track, by folding the onsets into FOLD_BINS phases. The track
# is then read in windows of FOLD_WINDOW beats: in each, how far the phase
# of the grid is from the average phase to the strongest one (0..1);
# STEADY is the least mean of that over the windows, weighted by onsets.
STEADY = 0.75
FOLD_RANGE = 0.06
FOLD_DRIFT = 0.05
FOLD_BINS = 8
FOLD_WINDOW = 32

# Beat periods tried against the steady one, and how much stronger the
# onsets on their grid must be to replace it. Half and double are left out:
# they cut on the same bars.
RELATED = (4.0 / 3.0, 3.0 / 4.0, 3.0 / 2.0, 2.0 / 3.0)
RELATED_GAIN = 1.15

# More units than this are merged in pairs: bounds the matrices.
MAX_UNITS = 2000

# Rhythm: onset steps per beat and the band edges of the onsets, Hz.
STEPS = 4
ONSET_EDGES = (250.0, 3000.0)
ONSET_SMOOTH = np.array([0.25, 0.5, 0.25])

# What puts the four features on one 0..1 axis, set so that 0.7 is where
# a part played again and another part separate on the tracks the service
# was tuned on (README). Timbre and energy are distances in dB turned into
# exp(-(d / scale)^2): 0.7 is a difference of 0.6 of the scale. Harmony
# and rhythm are correlations raised to a power: 0.7 is a correlation of
# 0.7^(1 / power).
TIMBRE_SCALE = 5.0  # dB, RMS difference of the smoothed mel spectra
ENERGY_SCALE = 3.5  # dB, RMS difference of the beat levels
HARMONY_POWER = 0.7
RHYTHM_POWER = 0.7
RHYTHM_FLOOR = 0.05  # onset variance under which two blocks have no rhythm to compare
OUTLIER = 1.5  # a beat counts for at most this many scales of distance: one odd beat does not veto a block
CHROMA_POWER = 0.5  # compression of the chroma energies
CHROMA_SMOOTH = np.array([0.25, 0.5, 0.25])  # over neighbouring beats: the chord, not the passing note

# Kept pieces are never shorter than MIN_PIECE and dropped ones never
# shorter than MIN_GAP: a join is not worth a couple of seconds. A stretch
# under MIN_ODD that differs inside a repeat (a fill, a beat off) is not a
# part of its own: it goes with the repeat.
MIN_PIECE = 5.0
MIN_GAP = 6.0
MIN_ODD = 2.5

# A kept part never stands for more than COVER times its own length: a
# loop that fills most of a track keeps a share of the condensed version.
COVER = 8.0

# A repeat that starts up to a quarter of a block later replaces the first
# one found when its mean similarity is higher by BETTER.
BETTER = 0.02

# Choice of the kept occurrence of a group: one join less is worth JOIN,
# a decibel louder LOUD (at most LOUD_CAP dB count), likeness to the
# other occurrences ALIKE per unit of similarity. A candidate must be
# within SLACK of the threshold to every other occurrence.
JOIN = 1.0
LOUD = 0.15
LOUD_CAP = 3.0
ALIKE = 3.0
SLACK = 0.05
CANDIDATES = 12


class AudioError(Exception):
    """The upload cannot be processed; code is the error code of the answer."""

    def __init__(self, message, code="invalid_audio"):
        super().__init__(message)
        self.code = code


class Deadline:
    """The processing time limit of one request."""

    def __init__(self, seconds=TIMEOUT):
        self.at = time.monotonic() + seconds

    def check(self):
        """Raise the timeout error once the limit has passed."""

        if time.monotonic() > self.at:
            raise AudioError("processing timed out", "timeout")


def num(value, digits=3):
    """A finite rounded float or None."""

    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return round(value, digits)


def decode(path):
    """Decode any local audio file to 22050 Hz mono float32 with ffmpeg."""

    with tempfile.TemporaryDirectory(prefix="condense-decode-") as tmp:
        wav = os.path.join(tmp, "audio.wav")
        try:
            subprocess.run([
                FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-protocol_whitelist", "file,pipe", "-i", os.fspath(path),
                "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(SR),
                "-t", str(MAX_SECONDS + 1), "-c:a", "pcm_f32le", "-y", wav,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=FFMPEG_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise AudioError("decoding timed out", "timeout") from exc
        except (subprocess.CalledProcessError, OSError) as exc:
            raise AudioError("unable to decode audio") from exc
        y, sr = sf.read(wav, dtype="float32")

    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        raise AudioError("unexpected sample rate after decoding")

    seconds = len(y) / sr
    if seconds > MAX_SECONDS:
        raise AudioError(f"audio is longer than {MAX_SECONDS} seconds")
    if seconds < MIN_SECONDS:
        raise AudioError(f"audio is shorter than {MIN_SECONDS:g} second", "too_short")
    if not np.isfinite(y).all():
        raise AudioError("audio has non finite samples")

    return np.ascontiguousarray(y)


def spectra(y, deadline):
    """Frame level mel power, chroma energy and power: (mel, chroma, power).

    The STFT is taken in chunks and never kept: the memory does not grow
    with the spectrogram of the whole track.
    """

    frames = 1 + len(y) // HOP
    half = N_FFT // 2
    mel_fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS).astype(np.float32)
    chroma_fb = librosa.filters.chroma(sr=SR, n_fft=N_FFT, tuning=0.0).astype(np.float32)

    mel = np.empty((N_MELS, frames), dtype=np.float32)
    chroma = np.empty((12, frames), dtype=np.float32)
    power = np.empty(frames, dtype=np.float32)
    for a in range(0, frames, CHUNK):
        deadline.check()
        b = min(a + CHUNK, frames)
        # the samples of the frames a..b, centred, zeros beyond both ends of the signal
        lo, hi = a * HOP - half, (b - 1) * HOP + half
        part = y[max(lo, 0):min(hi, len(y))]
        if lo < 0 or hi > len(y):
            part = np.pad(part, (max(-lo, 0), max(hi - len(y), 0)))
        D = librosa.stft(part, n_fft=N_FFT, hop_length=HOP, center=False)
        P = (D.real ** 2 + D.imag ** 2).astype(np.float32)
        del D
        mel[:, a:b] = mel_fb @ P
        chroma[:, a:b] = chroma_fb @ P
        power[a:b] = P.sum(axis=0) * (2.0 / N_FFT ** 2)
        del P

    return mel, chroma, power


def pulse(onset_env, period):
    """Autocorrelation of the onset envelope at the beat period, 0..1."""

    x = onset_env - onset_env.mean()
    total = float(np.dot(x, x))
    if total <= 0 or period < 2:
        return 0.0

    best = 0.0
    for lag in range(max(1, int(period * 0.95)), min(len(x) - 1, int(math.ceil(period * 1.05))) + 1):
        best = max(best, float(np.dot(x[:-lag], x[lag:])) / total)

    return best


def strength(onset_env, points):
    """Mean onset strength at the points, a frame of slack on both sides."""

    i = np.clip(np.round(points).astype(int), 1, len(onset_env) - 2)
    return float(np.maximum(np.maximum(onset_env[i - 1], onset_env[i]), onset_env[i + 1]).mean())


def steady_grid(onset_env, period, exact=False):
    """The constant tempo that lines the onsets up best: (first point, period) in fractional frames, or None.

    The onset peaks are folded at every period within FOLD_RANGE of the
    given one (at that period alone when exact); the period that piles
    them up at one phase wins and is refined by a line through the
    onsets near its grid. None when the onsets leave that phase along
    the track: the tempo is not constant.
    """

    peaks = scipy.signal.find_peaks(onset_env)[0]
    if len(peaks) < MIN_BEATS:
        return None

    # peak positions between frames, by a parabola through the three values
    a, b, c = onset_env[peaks - 1], onset_env[peaks], onset_env[peaks + 1]
    at = peaks + 0.5 * (a - c) / np.minimum(a - 2.0 * b + c, -1e-9)
    weight = b.astype(np.float64)

    # periods close enough that the best one drifts under FOLD_DRIFT of a beat over the track
    count = len(onset_env) / period
    periods = np.array([period]) if exact else period * np.arange(1.0 - FOLD_RANGE, 1.0 + FOLD_RANGE, FOLD_DRIFT / count)

    best = (-1.0, period, 0)
    for i in range(0, len(periods), 128):
        batch = periods[i:i + 128]
        bins = (np.mod(at[None, :] / batch[:, None], 1.0) * FOLD_BINS).astype(np.int64) % FOLD_BINS
        bins += FOLD_BINS * np.arange(len(batch))[:, None]
        hist = np.bincount(bins.ravel(), weights=np.broadcast_to(weight, bins.shape).ravel(), minlength=len(batch) * FOLD_BINS)
        hist = hist.reshape(len(batch), FOLD_BINS)
        hist = hist + 0.5 * (np.roll(hist, 1, axis=1) + np.roll(hist, -1, axis=1))
        j = int(hist.max(axis=1).argmax())
        if hist[j].max() > best[0]:
            best = (float(hist[j].max()), float(batch[j]), int(hist[j].argmax()))

    _, period, phase_bin = best
    first = (phase_bin + 0.5) / FOLD_BINS * period
    k = np.round((at - first) / period)
    near = np.abs(at - first - k * period) < 0.15 * period
    if near.sum() < MIN_BEATS or np.ptp(k[near]) == 0:
        return None

    period, first = np.polyfit(k[near], at[near], 1, w=np.sqrt(weight[near]))
    if not math.isfinite(period) or period < 2:
        return None

    # window by window: is the phase the onsets pile up at the one of the grid
    place = (at - first) / period
    window = (place // FOLD_WINDOW).astype(np.int64)
    window -= window.min()
    phase = np.round(np.mod(place, 1.0) * FOLD_BINS).astype(np.int64) % FOLD_BINS
    hist = np.bincount(window * FOLD_BINS + phase, weights=weight, minlength=(int(window.max()) + 1) * FOLD_BINS).reshape(-1, FOLD_BINS)
    hist = hist + 0.5 * (np.roll(hist, 1, axis=1) + np.roll(hist, -1, axis=1))
    mean = hist.mean(axis=1)
    on_grid = np.clip((hist[:, 0] - mean) / np.maximum(hist.max(axis=1) - mean, 1e-12), 0.0, 1.0)
    if float(mean.sum()) <= 0 or float((mean * on_grid).sum() / mean.sum()) < STEADY:
        return None

    return float(first % period), float(period)


def tempo_of(onset_env):
    """The tempo librosa picks, bpm, from the tempogram taken CHUNK frames at a time.

    The tempogram of a whole long track takes gigabytes; its mean over
    time is all the estimate needs.
    """

    total, weight = 0.0, 0
    for a in range(0, len(onset_env), CHUNK):
        part = onset_env[a:a + CHUNK]
        if len(part) < TEMPOGRAM_WIN and a > 0:
            break
        tg = librosa.feature.tempogram(onset_envelope=part, sr=SR, hop_length=HOP, win_length=TEMPOGRAM_WIN)
        total = total + tg.sum(axis=1)
        weight += tg.shape[1]

    bpm = librosa.feature.tempo(tg=(total / weight)[:, None], sr=SR, hop_length=HOP)

    return float(np.atleast_1d(bpm)[0])


def beat_grid(onset_env, frames):
    """Unit bounds in fractional frames on the beats and the tempo: (bounds, bpm), or (None, None) without a pulse.

    The beats are those of the librosa tracker. When one constant tempo
    fits the onsets all along the track, its even grid is used instead:
    the tracker moves in whole frames and runs at its own pace through
    passages with weak onsets, which puts repeats of one part on
    different beats.
    """

    bpm = tempo_of(onset_env)
    if not math.isfinite(bpm) or bpm <= 0:
        return None, None
    _, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=SR, hop_length=HOP, bpm=bpm)
    beats = np.unique(np.asarray(beats, dtype=int))
    beats = beats[(beats > 0) & (beats < frames)]
    if len(beats) < MIN_BEATS:
        return None, None

    points = beats.astype(np.float64)
    period = float(np.median(np.diff(beats)))
    if period < 2 or pulse(onset_env, period) < MIN_PULSE or strength(onset_env, points) < MIN_ATTACK:
        return None, None

    steady = steady_grid(onset_env, period)
    if steady is not None:
        # the tracker now and then counts three where the music counts four or
        # two: parts then repeat a fraction of a beat off. A tempo so related
        # with clearly stronger onsets on its grid is the one to cut on.
        base = steady[1]
        best = RELATED_GAIN * strength(onset_env, np.arange(steady[0], frames, base))
        for ratio in RELATED:
            other = steady_grid(onset_env, base * ratio, exact=True)
            if other is not None and strength(onset_env, np.arange(other[0], frames, other[1])) > best:
                steady, best = other, strength(onset_env, np.arange(other[0], frames, other[1]))
        points, period = np.arange(steady[0], frames, steady[1]), steady[1]

    # the tracker leaves weak beats out at both ends: the grid goes on at the same pace
    head = np.arange(points[0] - period, 0, -period)[::-1]
    tail = np.arange(points[-1] + period, frames, period)
    bounds = np.concatenate([head, points, tail])
    bounds = bounds[(bounds > period / 2) & (bounds < frames - period / 2)]
    bounds = np.unique(np.concatenate([[0.0], bounds, [float(frames)]]))

    return bounds, 60.0 * SR / (HOP * period)


def fixed_grid(frames):
    """Unit bounds in fractional frames every GRID_SECONDS."""

    step = GRID_SECONDS * SR / HOP

    return np.concatenate([np.arange(0, frames - step / 2, step), [float(frames)]])


def unit_mean(x, bounds):
    """Mean of the frames of every unit; x is (features, frames) or (frames,), bounds are fractional frames."""

    x = np.atleast_2d(x)
    bounds = np.round(bounds).astype(int)
    total = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1, dtype=np.float64)], axis=1)

    return (total[:, bounds[1:]] - total[:, bounds[:-1]]) / np.diff(bounds)


def onset_steps(envs, bounds):
    """Onset strength of every band in STEPS equal steps of every unit: (units, bands * STEPS)."""

    frames = envs.shape[1]
    edges = np.linspace(bounds[:-1], bounds[1:], STEPS + 1, axis=1).reshape(-1)  # fractional frames
    grid = np.arange(frames + 1)

    out = []
    for env in envs:
        env = np.convolve(env, ONSET_SMOOTH, mode="same")  # a beat a frame off is the same beat
        scale = float(env.mean())
        total = np.concatenate([[0.0], np.cumsum(env, dtype=np.float64)])
        at = np.interp(edges, grid, total).reshape(len(bounds) - 1, STEPS + 1)
        steps = np.diff(at, axis=1) / (np.diff(bounds)[:, None] / STEPS)
        out.append(steps / scale if scale > 0 else np.zeros_like(steps))

    return np.concatenate(out, axis=1)


class Units:
    """The track in units (beats, or steps of a fixed grid) with their features."""

    def __init__(self, y, deadline):
        frames = 1 + len(y) // HOP
        mel, chroma, power = spectra(y, deadline)
        mel_db = librosa.power_to_db(mel, ref=1.0, top_db=None)
        mel_db = np.maximum(mel_db, mel_db.max() - 80.0)
        del mel

        onset_env = librosa.onset.onset_strength(S=mel_db, sr=SR, hop_length=HOP)
        centers = librosa.mel_frequencies(n_mels=N_MELS + 2, fmax=SR / 2)[1:-1]
        channels = [0, int(np.searchsorted(centers, ONSET_EDGES[0])), int(np.searchsorted(centers, ONSET_EDGES[1])), N_MELS]
        band_env = librosa.onset.onset_strength_multi(S=mel_db, sr=SR, hop_length=HOP, channels=channels)
        deadline.check()

        self.warnings = []
        self.tempo = None
        bounds = None
        if float(onset_env.max()) > 0:
            bounds, self.tempo = beat_grid(onset_env, frames)
        if bounds is None:
            bounds = fixed_grid(frames)
            self.warnings.append(f"no steady beat found: the cuts are on a fixed grid of {GRID_SECONDS:g} seconds")

        while len(bounds) - 1 > MAX_UNITS:
            bounds = np.unique(np.concatenate([bounds[::2], bounds[-1:]]))

        self.bounds = bounds
        self.count = len(bounds) - 1
        self.times = bounds * (HOP / SR)
        self.times[-1] = len(y) / SR
        self.step = float(np.median(np.diff(self.times)))

        # energy: level of the unit, dB
        level = unit_mean(power, bounds)[0]
        self.energy = 10.0 * np.log10(np.maximum(level, 1e-12))
        loud = self.energy > self.energy.max() - QUIET_DB

        # harmony: compressed chroma, centred and of unit length; quiet units have none
        c = unit_mean(chroma, bounds).T
        c = np.power(c / np.maximum(c.max(axis=1, keepdims=True), 1e-20), CHROMA_POWER)
        c = np.stack([np.convolve(c[:, k], CHROMA_SMOOTH, mode="same") for k in range(12)], axis=1)
        c -= c.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(c, axis=1, keepdims=True)
        self.chroma = np.where(norm > 1e-9, c / np.maximum(norm, 1e-9), 0.0)
        self.chroma[~loud] = 0.0
        self.quiet = ~loud | (norm[:, 0] <= 1e-9)

        # timbre: MFCC 1.. of the mean dB mel spectrum, scaled so that the
        # distance of two units is the RMS difference of their smoothed spectra in dB
        m = scipy.fft.dct(unit_mean(mel_db, bounds).T, type=2, norm="ortho", axis=1)[:, 1:N_MFCC]
        self.timbre = m / math.sqrt(N_MELS)

        # rhythm: where in the beat the onsets of each band fall
        self.rhythm = onset_steps(band_env, bounds)

    def seconds(self, a, b):
        """Length of the units a..b."""

        return float(self.times[b] - self.times[a])


def diag_sum(a, n):
    """Sums along the diagonals: out[i, j] = sum of a[i + k, j + k] for k < n."""

    size = a.shape[0]
    total = np.zeros((size + 1, size + 1), dtype=np.float64)
    for i in range(size):
        total[i + 1, 1:] = total[i, :-1] + a[i]

    return total[n:, n:] - total[:-n, :-n]


def window_sum(x, n):
    """Sums of every n consecutive values."""

    total = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])

    return total[n:] - total[:-n]


class Likeness:
    """How alike two stretches of the track are, feature by feature."""

    def __init__(self, units):
        u = units
        both_quiet = np.outer(u.quiet, u.quiet)
        self.harmony = np.clip(u.chroma @ u.chroma.T, 0.0, 1.0)
        self.harmony[both_quiet] = 1.0

        sq = (u.timbre ** 2).sum(axis=1)
        self.timbre = np.clip(sq[:, None] + sq[None, :] - 2.0 * (u.timbre @ u.timbre.T), 0.0, (OUTLIER * TIMBRE_SCALE) ** 2)
        self.energy = np.minimum((u.energy[:, None] - u.energy[None, :]) ** 2, (OUTLIER * ENERGY_SCALE) ** 2)
        # two silent units are alike whatever the noise floor does
        self.timbre[both_quiet] = 0.0
        self.energy[both_quiet] = 0.0

        self.rhythm = u.rhythm @ u.rhythm.T
        self.rhythm_sum = u.rhythm.sum(axis=1)
        self.rhythm_sq = (u.rhythm ** 2).sum(axis=1)
        self.rhythm_dims = u.rhythm.shape[1]

    @staticmethod
    def near(distance):
        """Similarity of a mean squared distance already divided by its scale."""

        return np.exp(-distance)

    def rhythm_of(self, dot, sum_a, sum_b, sq_a, sq_b, n):
        """Correlation of two onset patterns of n values; two patterns without onsets are alike."""

        cov = dot - sum_a * sum_b / n
        var = (sq_a - sum_a ** 2 / n) + (sq_b - sum_b ** 2 / n)
        floor = RHYTHM_FLOOR * n

        return np.clip((2.0 * cov + floor) / (var + floor), 0.0, 1.0) ** RHYTHM_POWER

    def blocks(self, n):
        """The four similarities of every pair of blocks of n units: dict of (count - n + 1)^2 matrices."""

        s = window_sum(self.rhythm_sum, n)
        q = window_sum(self.rhythm_sq, n)

        return {
            "harmony": (diag_sum(self.harmony, n) / n) ** HARMONY_POWER,
            "timbre": self.near(diag_sum(self.timbre, n) / (n * TIMBRE_SCALE ** 2)),
            "energy": self.near(diag_sum(self.energy, n) / (n * ENERGY_SCALE ** 2)),
            "rhythm": self.rhythm_of(diag_sum(self.rhythm, n), s[:, None], s[None, :], q[:, None], q[None, :], n * self.rhythm_dims),
        }

    def pair(self, a, b, n):
        """Similarity of the n units from a and the n units from b: the least of the four."""

        if a == b:
            return 1.0

        i = np.arange(n)
        harmony = float(self.harmony[a + i, b + i].mean()) ** HARMONY_POWER
        timbre = float(self.near(self.timbre[a + i, b + i].mean() / TIMBRE_SCALE ** 2))
        energy = float(self.near(self.energy[a + i, b + i].mean() / ENERGY_SCALE ** 2))
        rhythm = float(self.rhythm_of(
            self.rhythm[a + i, b + i].sum(),
            self.rhythm_sum[a:a + n].sum(), self.rhythm_sum[b:b + n].sum(),
            self.rhythm_sq[a:a + n].sum(), self.rhythm_sq[b:b + n].sum(),
            n * self.rhythm_dims,
        ))

        return min(harmony, timbre, energy, rhythm)

    def repeats(self, n):
        """Unit level repeat matrix: out[a, b] is the best similarity of a block of n units that has a and b at the same place.

        One feature that does not match vetoes the block: the similarity
        of two blocks is the least of the four. Blocks closer than n
        units overlap and are not compared.
        """

        size = self.harmony.shape[0]
        least = None
        for part in self.blocks(n).values():
            least = part if least is None else np.minimum(least, part, out=least)

        least = least.astype(np.float32)
        i = np.arange(least.shape[0])
        least[np.abs(i[:, None] - i[None, :]) < n] = 0.0

        out = np.zeros((size, size), dtype=np.float32)
        m = least.shape[0]
        for k in range(n):
            np.maximum(out[k:k + m, k:k + m], least, out=out[k:k + m, k:k + m])

        return out


def best_run(match, keep, threshold, block, shortest, j):
    """The kept earlier stretch that the units from j on repeat best: (area, length, source start) or None.

    A candidate starts at least a block earlier and is followed for as
    long as its units are kept and match. The best has the largest sum
    of similarity above the threshold: long and alike.
    """

    size = match.shape[0]
    last = j - block + 1
    if last <= 0:
        return None
    cand = np.flatnonzero((match[j, :last] >= threshold) & keep[:last])
    if cand.size == 0:
        return None

    run = np.zeros(cand.size, dtype=int)
    area = np.zeros(cand.size)
    alive = np.arange(cand.size)
    k = 0
    while j + k < size and alive.size:
        i = cand[alive] + k
        ok = i < j
        ok[ok] = keep[i[ok]] & (match[j + k, i[ok]] >= threshold)
        alive = alive[ok]
        run[alive] += 1
        area[alive] += match[j + k, i[ok]] - threshold
        k += 1

    area[run < shortest] = -1.0
    best = int(np.lexsort((-cand, area))[-1])  # the earliest on a tie
    if area[best] < 0:
        return None

    return float(area[best]), int(run[best]), int(cand[best])


def scan(match, threshold, block, shortest):
    """First pass, in time order: a stretch that repeats a kept earlier one is dropped.

    (keep, source): keep[u] says the unit stays, source[u] is the kept
    unit a dropped one repeats (itself when kept). A dropped unit always
    matches a kept one directly, never through a chain of repeats.
    """

    size = match.shape[0]
    keep = np.ones(size, dtype=bool)
    source = np.arange(size)
    look = max(1, block // 4)

    j = 0
    while j < size:
        found = best_run(match, keep, threshold, block, shortest, j)
        if found is None:
            j += 1
            continue

        # a repeat that starts a few units later and fits clearly better (the same
        # part on the beat, not half a bar off) wins over the one that is merely first
        start = j
        for w in range(1, look + 1):
            later = best_run(match, keep, threshold, block, shortest, j + w) if j + w < size else None
            if later is not None and later[0] >= found[0] and later[0] / later[1] > found[0] / found[1] + BETTER:
                found, start = later, j + w

        _, n, first = found
        keep[start:start + n] = False
        source[start:start + n] = first + np.arange(n)
        j = start + n

    return keep, source


def stretches(mask):
    """Maximal runs of equal values: list of (start, end, value)."""

    edges = np.flatnonzero(np.diff(mask.astype(np.int8))) + 1
    edges = np.concatenate([[0], edges, [len(mask)]])

    return [(int(a), int(b), bool(mask[a])) for a, b in zip(edges[:-1], edges[1:])]


def tidy(keep, source, times):
    """No short pieces.

    A kept stretch under MIN_ODD between a dropped one and another
    dropped one or the end is not a part of its own: it goes with the
    repeat before it, as more of the same when the kept stretch that one
    repeats goes on (source), else as its tail (source -1). A dropped
    stretch under MIN_GAP comes back. A kept stretch under MIN_PIECE
    grows into what follows.
    """

    size = len(keep)
    for a, b, kept in stretches(keep):
        if not kept or a == 0 or times[b] - times[a] >= MIN_ODD or (b < size and keep[b]):
            continue
        for u in range(a, b):
            s = source[u - 1] + 1 if source[u - 1] >= 0 else -1
            keep[u] = False
            source[u] = s if 0 <= s < a and keep[s] else -1

    changed = True
    while changed:
        changed = False
        for a, b, kept in stretches(keep):
            if not kept and times[b] - times[a] < MIN_GAP:
                keep[a:b] = True
                changed = True
        if changed:
            continue
        for a, b, kept in stretches(keep):
            if kept and times[b] - times[a] < MIN_PIECE and (a > 0 or b < size):
                keep[b if b < size else a - 1] = True
                changed = True
                break

    source[keep] = np.flatnonzero(keep)

    # a tail whose repeat came back is kept too
    for u in range(1, size):
        if source[u] < 0 and keep[u - 1]:
            keep[u] = True
            source[u] = u


def copies(keep, source):
    """Dropped stretches that follow one kept stretch unit by unit: list of (start, source start, length, tail).

    tail is the number of units after the stretch that go with it
    without a source of their own.
    """

    out = []
    u = 0
    size = len(keep)
    while u < size:
        if keep[u]:
            u += 1
            continue
        n = 1
        while u + n < size and not keep[u + n] and source[u + n] == source[u] + n:
            n += 1
        tail = 0
        while u + n + tail < size and source[u + n + tail] < 0:
            tail += 1
        out.append((u, int(source[u]), n, tail))
        u += n + tail

    return out


def atoms(keep, runs, times):
    """Kept stretches cut where a repeat starts or ends: list of (start, end), none shorter than MIN_PIECE when it has a neighbour."""

    cuts = set()
    for a, b, kept in stretches(keep):
        if kept:
            cuts.update((a, b))
    for _, s, n, _ in runs:
        cuts.update((s, s + n))

    cuts = sorted(cuts)
    parts = [[a, b] for a, b in zip(cuts[:-1], cuts[1:]) if keep[a]]

    def seconds(i):
        return times[parts[i][1]] - times[parts[i][0]]

    while True:
        merged = False
        for _, i in sorted((seconds(i), i) for i in range(len(parts)) if seconds(i) < MIN_PIECE):
            near = []
            if i > 0 and parts[i - 1][1] == parts[i][0]:
                near.append((seconds(i - 1), i - 1))
            if i + 1 < len(parts) and parts[i + 1][0] == parts[i][1]:
                near.append((seconds(i + 1), i + 1))
            if not near:
                continue
            j = min(near)[1]
            lo, hi = min(i, j), max(i, j)
            parts[lo][1] = parts[hi][1]
            del parts[hi]
            merged = True
            break
        if not merged:
            break

    return [(a, b) for a, b in parts]


class Member:
    """One occurrence of a part: the units start..end repeat the part from offset on; tail more units go with it."""

    def __init__(self, start, end, offset=0, tail=0):
        self.start = start
        self.end = end
        self.offset = offset
        self.tail = tail

    @property
    def stop(self):
        """Where the occurrence ends, its tail included."""

        return self.end + self.tail


class Group:
    """The occurrences of one part of the track."""

    def __init__(self, start, end):
        self.length = end - start
        self.members = [Member(start, end)]
        self.kept = [0]  # indices of the kept members, the first stands for the dropped ones

    def whole(self, m):
        """The member repeats the part from its first to its last unit."""

        return m.offset == 0 and m.end - m.start == self.length

    def first(self):
        """The kept member that stands for the dropped ones."""

        return self.members[self.kept[0]]

    def spans(self):
        """Unit ranges of the kept members."""

        return [(self.members[i].start, self.members[i].stop) for i in self.kept]


def group(parts, runs):
    """A group for every kept part with the dropped stretches that repeat it."""

    out = []
    for a, b in parts:
        g = Group(a, b)
        for d, s, n, tail in runs:
            lo, hi = max(a, s), min(b, s + n)
            if lo < hi:
                g.members.append(Member(d + lo - s, d + hi - s, lo - a, tail if hi == s + n else 0))
        out.append(g)

    return out


def joins(groups):
    """Number of separate kept stretches."""

    kept = sorted(span for g in groups for span in g.spans())
    return sum(1 for i, (a, _) in enumerate(kept) if i == 0 or kept[i - 1][1] != a)


def choose(groups, units, like, threshold, deadline):
    """Pick the occurrence to keep in every group that repeats.

    A candidate repeats the whole part and is alike every other
    occurrence directly, not only through the first one. Among them:
    fewer separate kept stretches first, then the louder and the more
    typical occurrence. At most CANDIDATES of a group are tried, the
    best by loudness and likeness.
    """

    worth = []
    for g in groups:
        deadline.check()
        scores = {}
        if len(g.members) > 1:
            levels = [float(units.energy[m.start:m.end].mean()) for m in g.members]
            for i, m in enumerate(g.members):
                if not g.whole(m):
                    continue
                sims = [like.pair(m.start + o.offset, o.start, o.end - o.start) for o in g.members if o is not m]
                if i > 0 and min(sims) < threshold - SLACK:
                    continue
                loud = max(-LOUD_CAP, min(LOUD_CAP, levels[i] - float(np.mean(levels))))
                scores[i] = ALIKE * float(np.mean(sims)) + LOUD * loud
        best = sorted(scores, key=lambda i: (-scores[i], i))[:CANDIDATES]
        worth.append({i: scores[i] for i in best})

    for _ in range(10):
        changed = False
        for g, scores in zip(groups, worth):
            if len(scores) < 2:
                continue
            deadline.check()
            current = g.kept[0]
            best, best_value = current, None
            for i in sorted(scores):
                g.kept = [i]
                value = scores[i] - JOIN * joins(groups)
                if best_value is None or value > best_value + 1e-9:
                    best, best_value = i, value
            g.kept = [best]
            changed = changed or best != current
        if not changed:
            break


def gaps(groups, units):
    """Dropped stretches between kept ones: list of (seconds, start, end) in units."""

    out = []
    at = 0
    for a, b in sorted(span for g in groups for span in g.spans()) + [(units.count, units.count)]:
        if a > at:
            out.append((units.seconds(at, a), at, a))
        at = max(at, b)

    return out


def fill(groups, units, like, min_keep):
    """Keep more occurrences where one is not enough.

    Dropped gaps under MIN_GAP are closed. A group keeps at least 1 /
    COVER of its length, growing from its kept occurrence. Then more
    occurrences are kept until min_keep seconds stay.
    """

    def close():
        while True:
            short = [(a, b) for seconds, a, b in gaps(groups, units) if seconds < MIN_GAP]
            if not short:
                return
            for a, b in short:
                for g in groups:
                    g.kept += [i for i, m in enumerate(g.members) if i not in g.kept and m.start >= a and m.stop <= b]

    def kept_seconds():
        return sum(units.seconds(a, b) for g in groups for a, b in g.spans())

    close()
    for g in groups:
        total = sum(units.seconds(m.start, m.stop) for m in g.members)
        while sum(units.seconds(a, b) for a, b in g.spans()) * COVER < total and len(g.kept) < len(g.members):
            spans = g.spans()
            ends, starts = {b for _, b in spans}, {a for a, _ in spans}
            # the occurrence that follows a kept one, then the one before, then the earliest
            g.kept.append(min((i for i in range(len(g.members)) if i not in g.kept), key=lambda i: (
                0 if g.members[i].start in ends else 1 if g.members[i].stop in starts else 2, g.members[i].start)))
    close()

    while kept_seconds() < min_keep:
        spans = [span for g in groups for span in g.spans()]
        ends, starts = {b for _, b in spans}, {a for a, _ in spans}
        best = None
        for gi, g in enumerate(groups):
            base = g.first().start - g.first().offset
            for i, m in enumerate(g.members):
                if i in g.kept:
                    continue
                # next to a kept stretch first, then the least alike, then the earliest
                key = (0 if m.start in ends else 1 if m.stop in starts else 2, like.pair(m.start, base + m.offset, m.end - m.start), m.start)
                if best is None or key < best[0]:
                    best = (key, gi, i)
        if best is None:
            break
        groups[best[1]].kept.append(best[2])
        close()


def cut_list(groups, units, like):
    """Segments and groups of the answer, in seconds."""

    t = units.times
    segments, described = [], []
    for number, g in enumerate(sorted(groups, key=lambda g: min(m.start for m in g.members)), 1):
        first = g.first()
        base = first.start - first.offset
        sims = [like.pair(m.start, base + m.offset, m.end - m.start) for m in g.members if m is not first]
        dropped = sum(units.seconds(m.start, m.stop) for i, m in enumerate(g.members) if i not in g.kept)
        members = sorted(g.members, key=lambda m: m.start)

        described.append({
            "id": number,
            "repeats": len(members),
            "seconds": num(sum(units.seconds(m.start, m.stop) for m in members)),
            "similarity": num(max(0.0, min(1.0, float(np.mean(sims)))) if sims else 1.0, 4),
            "members": [{"start": num(t[m.start]), "end": num(t[m.stop])} for m in members],
        })

        # kept members of one group that touch are one segment
        pieces = []
        for m in sorted((g.members[i] for i in g.kept), key=lambda m: m.start):
            if pieces and pieces[-1][1] == m.start:
                pieces[-1][1] = m.stop
                pieces[-1][2] = pieces[-1][2] or m is first
            else:
                pieces.append([m.start, m.stop, m is first])
        for a, b, stands in pieces:
            segments.append({
                "start": num(t[a]),
                "end": num(t[b]),
                "group": number,
                "rank": 0,
                "repeats": len(members),
                "covers": num(units.seconds(a, b) + (dropped if stands else 0.0)),
                "_level": float(units.energy[a:b].mean()),
            })

    # rank: what stands for the most of the track first, the louder on a tie
    segments.sort(key=lambda s: (-s["covers"], -s["_level"], s["start"]))
    for rank, s in enumerate(segments, 1):
        s["rank"] = rank
        del s["_level"]
    segments.sort(key=lambda s: s["start"])

    return segments, described


def answer(started, duration, units, block, threshold, segments, groups, warnings):
    """The answer of the service."""

    condensed = sum(s["end"] - s["start"] for s in segments)

    return {
        "engine": "condense",
        "version": VERSION,
        "elapsed_ms": int((time.monotonic() - started) * 1000),
        "duration": num(duration),
        "condensed_seconds": num(condensed),
        "ratio": num(min(1.0, condensed / duration), 4),
        "tempo": num(units.tempo, 2) if units is not None else None,
        "block_seconds": num(block),
        "threshold": num(threshold, 4),
        "segments": segments,
        "groups": groups,
        "warnings": warnings,
    }


def whole(duration):
    """The cut list that keeps everything."""

    d = num(duration)
    segments = [{"start": 0.0, "end": d, "group": 1, "rank": 1, "repeats": 1, "covers": d}]
    groups = [{"id": 1, "repeats": 1, "seconds": d, "similarity": 1.0, "members": [{"start": 0.0, "end": d}]}]

    return segments, groups


def compute(y, block_seconds=None, threshold=None, min_keep_seconds=None, deadline=None):
    """The cut list of a 22050 Hz mono signal."""

    started = time.monotonic()
    deadline = deadline or Deadline()
    y = np.ascontiguousarray(y, dtype=np.float32)
    block_seconds = BLOCK_SECONDS if block_seconds is None else float(block_seconds)
    threshold = THRESHOLD if threshold is None else float(threshold)
    min_keep = MIN_KEEP_SECONDS if min_keep_seconds is None else float(min_keep_seconds)
    duration = len(y) / SR

    if math.sqrt(float(np.dot(y, y)) / max(len(y), 1)) < SILENCE_RMS:
        return answer(started, duration, None, block_seconds, threshold, *whole(duration), ["signal is silent: nothing to compare"])
    if duration < 2 * block_seconds or duration <= min_keep:
        return answer(started, duration, None, block_seconds, threshold, *whole(duration), ["track is too short to condense: all of it is kept"])

    units = Units(y, deadline)
    warnings = list(units.warnings)

    # block length in units: whole bars of four beats on a beat grid
    block = int(round(block_seconds / units.step))
    if units.tempo is not None:
        block = 4 * int(round(block / 4))
    block = max(4, block)
    used = block * units.step
    if units.count < 2 * block:
        return answer(started, duration, units, used, threshold, *whole(duration), warnings + ["track is too short to condense: all of it is kept"])

    like = Likeness(units)
    deadline.check()
    match = like.repeats(block)
    deadline.check()

    keep, source = scan(match, threshold, block, max(4, block // 2))
    del match
    tidy(keep, source, units.times)
    runs = copies(keep, source)
    groups = group(atoms(keep, runs, units.times), runs)
    deadline.check()

    choose(groups, units, like, threshold, deadline)
    fill(groups, units, like, min(min_keep, duration))
    segments, described = cut_list(groups, units, like)
    if len(described) == 1 and described[0]["repeats"] == 1:
        warnings.append("nothing repeats: all of the track is kept")

    return answer(started, duration, units, used, threshold, segments, described, warnings)


def condense(path, block_seconds=None, threshold=None, min_keep_seconds=None):
    """Decode a file and return the answer of the service."""

    started = time.monotonic()
    deadline = Deadline()
    y = decode(path)
    out = compute(y, block_seconds, threshold, min_keep_seconds, deadline)
    out["elapsed_ms"] = int((time.monotonic() - started) * 1000)

    return out


def warm_up():
    """Compile the numba kernels of librosa on half a minute of clicks over noise."""

    rng = np.random.default_rng(0)
    y = 0.05 * rng.standard_normal(SR * 30)
    y[::SR // 2] += 0.8
    compute(y.astype(np.float32), min_keep_seconds=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--block-seconds", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--min-keep-seconds", type=float)
    args = parser.parse_args()
    print(json.dumps(condense(args.file, args.block_seconds, args.threshold, args.min_keep_seconds), indent=2, allow_nan=False))

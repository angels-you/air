"""librosa: tempo, beats, key, spectral, timbre and rhythm descriptors.

The audio is decoded by ffmpeg to 22050 Hz mono. Only aggregated values,
beat times and coarse curves (at most CURVE_POINTS windows) are returned;
frame level arrays never leave the service.

Key detection: Krumhansl-Schmuckler (Krumhansl-Kessler profiles) on the
mean CQT chroma of the harmonic component, tuning corrected.
key_confidence is the Pearson correlation with the best matching profile
(clipped to [0, 1]); it is not a probability.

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
import scipy.signal
import soundfile as sf

SR = 22050
HOP = 512
N_FFT = 2048
N_MFCC = 20
TEMPOGRAM_WIN = 384  # frames, about 8.9 s
CURVE_POINTS = 60
CURVE_MIN_SECONDS = 5.0
MIN_SECONDS = 1.0
MAX_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS", "1800"))
FFMPEG = os.getenv("FFMPEG_PATH", "ffmpeg")
FFMPEG_TIMEOUT = int(os.getenv("FFMPEG_TIMEOUT", "120"))

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl & Kessler (1982) key profiles, tonic first.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Below this RMS the signal is treated as silence (no tempo, no key).
SILENCE_RMS = 1e-4

# Frames quieter than this are left out of the loudness statistics.
FLOOR_DB = -60.0

# Tempo refinement: candidates of this range are tried against the default
# of librosa; one wins when its beats are clearly more regular (interval
# variation below REFINE_CV of the default) and at least as strong.
REFINE_MIN_BPM = 60.0
REFINE_MAX_BPM = 200.0
REFINE_CV = 0.7

# Major and minor of one tonic closer than this: the scale is unknown.
SCALE_TIE = 0.02

# Band edges of the energy split, Hz.
BANDS = (("low", 0.0, 250.0), ("mid", 250.0, 4000.0), ("high", 4000.0, SR / 2 + 1))


class AudioError(Exception):
    """The upload cannot be analyzed; code is the error code of the answer."""

    def __init__(self, message, code="invalid_audio"):
        super().__init__(message)
        self.code = code


def num(value, digits=4):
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


def num_list(values, digits=4):
    """A list of finite rounded floats, or None when any value is not finite."""

    out = [num(v, digits) for v in np.asarray(values, dtype=np.float64).reshape(-1)]
    if not out or any(v is None for v in out):
        return None
    return out


def stats(values, digits=3, positive=False):
    """mean/std/min/max of the finite values."""

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if positive:
        values = values[values > 0]
    if values.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None}
    return {
        "mean": num(values.mean(), digits),
        "std": num(values.std(), digits),
        "min": num(values.min(), digits),
        "max": num(values.max(), digits),
    }


def decode(path):
    """Decode any local audio file to 22050 Hz mono float32 with ffmpeg."""

    with tempfile.TemporaryDirectory(prefix="librosa-decode-") as tmp:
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


def key_candidates(chroma_mean):
    """All 24 keys by Pearson correlation with the key profiles, best first."""

    chroma_mean = np.asarray(chroma_mean, dtype=np.float64)
    if chroma_mean.shape != (12,) or not np.all(np.isfinite(chroma_mean)) or np.std(chroma_mean) < 1e-9:
        return []

    out = []
    for tonic in range(12):
        for scale, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            r = np.corrcoef(chroma_mean, np.roll(profile, tonic))[0, 1]
            if np.isfinite(r):
                out.append((float(r), PITCHES[tonic], scale))

    out.sort(key=lambda x: -x[0])
    return out


def estimate_key(chroma_mean):
    """Return (key, scale, confidence) or (None, None, None)."""

    cands = key_candidates(chroma_mean)
    if not cands:
        return None, None, None
    r, key, scale = cands[0]
    return key, scale, max(0.0, min(1.0, r))


def windows(n_frames):
    """Frame ranges of the coarse curves: at most CURVE_POINTS windows of at least CURVE_MIN_SECONDS."""

    seconds = n_frames * HOP / SR
    if n_frames <= 0:
        return 0.0, []
    size = max(CURVE_MIN_SECONDS, seconds / CURVE_POINTS)
    step = max(1, int(round(size * SR / HOP)))
    return step * HOP / SR, [(i, min(i + step, n_frames)) for i in range(0, n_frames, step) if min(i + step, n_frames) - i >= step // 2 or i == 0]


def tempo_candidates(tg_mean, bpm):
    """Peaks of the mean autocorrelation tempogram between 40 and 240 bpm, and the pulse clarity at bpm."""

    freqs = librosa.tempo_frequencies(len(tg_mean), sr=SR, hop_length=HOP)  # freqs[0] is inf
    peaks, _ = scipy.signal.find_peaks(tg_mean)
    peaks = [p for p in peaks if 40.0 <= freqs[p] <= 240.0 and tg_mean[p] > 0]
    peaks.sort(key=lambda p: -tg_mean[p])
    cands = [{"bpm": num(freqs[p], 2), "strength": num(tg_mean[p], 4)} for p in peaks[:4]]

    clarity = None
    if bpm:
        lag = int(np.argmin(np.abs(freqs[1:] - bpm))) + 1
        clarity = num(max(0.0, min(1.0, float(tg_mean[lag]))), 4)

    return cands, clarity


def related(x, y, ratio, tol=0.04):
    """x is y times ratio within the tolerance."""

    return abs(x - y * ratio) <= tol * y * ratio


def track(onset_env, bpm):
    """Beats of one tempo with their regularity and strength: (frames, cv, strength) or None."""

    _, frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=SR, hop_length=HOP, bpm=bpm)
    frames = np.asarray(frames, dtype=int)
    frames = frames[frames < len(onset_env)]
    if len(frames) < 4:
        return None
    ibi = np.diff(frames).astype(np.float64)
    if ibi.mean() <= 0:
        return None
    return frames, float(ibi.std() / ibi.mean()), float(onset_env[frames].mean())


def pick_tempo(onset_env, tg, default):
    """The tempo and beats to report: (bpm, beat frames, refined).

    librosa picks the tempo with a prior around 120 bpm, which now and
    then prefers a weak peak near 120 over the real pulse. The tempo
    without the prior and the strongest tempogram peaks are tried too;
    another one replaces the default only when its beats are clearly more
    regular and no weaker. Half and double time are never swapped.
    """

    base = track(onset_env, default)
    if base is None:
        return None, None, False

    cands = []
    flat = librosa.feature.tempo(tg=tg, sr=SR, hop_length=HOP, prior=scipy.stats.uniform(30, 270))
    cands.append(float(np.atleast_1d(flat)[0]))
    peaks, _ = tempo_candidates(tg.mean(axis=1), None)
    cands.extend(c["bpm"] for c in peaks)

    best, best_bpm = base, default
    tried = []
    for c in cands:
        if c is None or not REFINE_MIN_BPM <= c <= REFINE_MAX_BPM:
            continue
        if any(related(c, default, r) for r in (1.0, 2.0, 0.5)) or any(related(c, t, 1.0, 0.01) for t in tried):
            continue
        tried.append(c)
        got = track(onset_env, c)
        if got is None:
            continue
        if got[1] < REFINE_CV * base[1] and got[2] >= base[2] and got[1] < best[1]:
            best, best_bpm = got, c

    return best_bpm, best[0], best_bpm != default


def compute(y):
    """All descriptors of a 22050 Hz mono signal: (features, data, warnings)."""

    sr = SR
    warnings = []
    seconds = y.shape[0] / float(sr)

    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    silent = float(np.max(rms)) < SILENCE_RMS if rms.size else True
    peak = float(np.max(np.abs(y))) if y.size else 0.0

    # one STFT for the spectral descriptors and the harmonic/percussive split
    D = librosa.stft(y, n_fft=N_FFT, hop_length=HOP)
    S = np.abs(D)
    D_h, D_p = librosa.decompose.hpss(D)
    del D
    h2 = float(np.sum(np.abs(D_h) ** 2))
    p2 = float(np.sum(np.abs(D_p) ** 2))
    y_harm = librosa.istft(D_h, hop_length=HOP, n_fft=N_FFT, length=y.shape[0])
    y_perc = librosa.istft(D_p, hop_length=HOP, n_fft=N_FFT, length=y.shape[0])
    del D_h, D_p

    f = librosa.feature
    centroid = f.spectral_centroid(S=S, sr=sr)[0]
    bandwidth = f.spectral_bandwidth(S=S, sr=sr)[0]
    rolloff = f.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]
    flatness = f.spectral_flatness(S=S)[0]
    contrast = f.spectral_contrast(S=S, sr=sr)
    power = S ** 2
    del S

    # energy split by band
    fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    per_bin = power.sum(axis=1)
    total = float(per_bin.sum())
    bands = {name: (num(float(per_bin[(fft_freqs >= lo) & (fft_freqs < hi)].sum()) / total, 4) if total > 0 else None) for name, lo, hi in BANDS}

    mel = f.melspectrogram(S=power, sr=sr, n_fft=N_FFT, hop_length=HOP)
    del power
    mfcc = f.mfcc(S=librosa.power_to_db(mel), sr=sr, n_mfcc=N_MFCC)
    del mel
    zcr = f.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0]

    # harmony: tuning corrected chroma of the harmonic part
    tuning = None
    chroma_mean = chroma_std = tonnetz_mean = None
    cands = []
    if not silent:
        try:
            tuning = float(librosa.estimate_tuning(y=y_harm, sr=sr, n_fft=N_FFT))
        except Exception:  # no pitched content
            tuning = None
            warnings.append("tuning could not be estimated")
        chroma = f.chroma_cqt(y=y_harm, sr=sr, hop_length=HOP, tuning=tuning)
        chroma_mean = chroma.mean(axis=1)
        chroma_std = chroma.std(axis=1)
        tonnetz_mean = f.tonnetz(chroma=chroma, sr=sr).mean(axis=1)
        cands = key_candidates(chroma_mean)
        del chroma
    del y_harm

    # rhythm
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    perc_env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=HOP)
    del y_perc

    bpm = None
    bpm_default = None
    refined = False
    beat_times = []
    beat_frames = np.array([], dtype=int)
    tempo_cands, clarity = [], None
    onset_rate = None
    onset_count = None

    if not silent:
        tg = f.tempogram(onset_envelope=onset_env, sr=sr, hop_length=HOP, win_length=TEMPOGRAM_WIN)
        tempo = float(np.atleast_1d(f.tempo(tg=tg, sr=sr, hop_length=HOP))[0])
        if math.isfinite(tempo) and tempo > 0:
            bpm_default = tempo
            bpm, frames, refined = pick_tempo(onset_env, tg, tempo)
            if bpm is not None:
                beat_frames = frames
                beat_times = [round(float(t), 3) for t in librosa.frames_to_time(frames, sr=sr, hop_length=HOP)]
        if bpm is None:
            warnings.append("no steady beat found: tempo is unknown")

        tempo_cands, clarity = tempo_candidates(tg.mean(axis=1), bpm)
        del tg

        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=HOP)
        onset_count = int(len(onsets))
        onset_rate = onset_count / seconds if seconds > 0 else None
    else:
        warnings.append("signal is silent: tempo and key are unknown")

    # beat intervals; the mean interval is finer than the tempo bins of the estimator
    ibi = np.diff(np.asarray(beat_times, dtype=np.float64)) if len(beat_times) >= 3 else np.array([])
    ibi_mean = float(ibi.mean()) if ibi.size else None
    ibi_std = float(ibi.std()) if ibi.size else None
    beat_strength = float(onset_env[beat_frames].mean()) if beat_frames.size else None
    bpm_fine = bpm
    if bpm is not None and ibi_mean and related(60.0 / ibi_mean, bpm, 1.0):
        bpm_fine = 60.0 / ibi_mean

    # loudness of the mono mix (the calibrated values are those of ffmpeg)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    loud = rms_db[rms_db > FLOOR_DB]
    dynamic_range = float(np.percentile(loud, 95) - np.percentile(loud, 10)) if loud.size >= 10 else None
    rms_total = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if y.size else 0.0
    crest = 20.0 * math.log10(peak / rms_total) if peak > 0 and rms_total > 0 else None

    # coarse curves
    size, wins = windows(len(rms))
    energy_points = []
    for a, b in wins:
        level = float(np.sqrt(np.mean(rms[a:b] ** 2)))
        energy_points.append(num(20.0 * math.log10(level), 2) if level > 1e-6 else None)  # digital silence: unknown
    tempo_points = []
    if ibi.size:
        mids = (np.asarray(beat_times[:-1]) + np.asarray(beat_times[1:])) / 2.0
        for a, b in wins:
            seg = ibi[(mids >= a * HOP / sr) & (mids < b * HOP / sr)]
            tempo_points.append(num(60.0 / seg.mean(), 2) if seg.size >= 3 else None)
    tempo_curve = stats([p for p in tempo_points if p is not None], 2, positive=True)
    onset_points = []
    for a, b in wins:
        seg = onset_env[a:min(b, len(onset_env))]
        onset_points.append(num(seg.mean(), 4) if seg.size else None)

    total_hp = h2 + p2
    best = cands[0] if cands else None
    scale = best[2] if best else None
    if len(cands) > 1 and cands[1][1] == best[1] and best[0] - cands[1][0] < SCALE_TIE:
        scale = None
        warnings.append("major and minor fit the tonic equally: the scale is unknown")
    features = {
        # tempo and rhythm
        "bpm": num(bpm_fine, 2),
        "bpm_tempogram": num(bpm, 2),
        "bpm_default": num(bpm_default, 2),
        "bpm_refined": refined if bpm is not None else None,
        "tempo_variation": tempo_curve["std"],
        "tempo_min": tempo_curve["min"],
        "tempo_max": tempo_curve["max"],
        "pulse_clarity": clarity,
        "beats_count": len(beat_times) if beat_times else None,
        "beat_interval_mean": num(ibi_mean, 4),
        "beat_interval_std": num(ibi_std, 4),
        "beat_regularity": num(1.0 - min(1.0, ibi_std / ibi_mean), 4) if ibi_mean else None,
        "beat_strength": num(beat_strength, 4),
        "onset_count": onset_count,
        "onset_rate": num(onset_rate, 3),
        "onset_strength_mean": num(np.mean(onset_env), 4) if onset_env.size else None,
        "onset_strength_std": num(np.std(onset_env), 4) if onset_env.size else None,
        "percussive_onset_strength_mean": num(np.mean(perc_env), 4) if perc_env.size else None,
        # harmony
        "key": best[1] if best else None,
        "scale": scale,
        "key_confidence": num(max(0.0, min(1.0, best[0])), 3) if best else None,
        "key_margin": num(best[0] - cands[1][0], 3) if len(cands) > 1 else None,
        "key_method": "krumhansl_schmuckler",
        "tuning_cents": num(tuning * 100.0, 1) if tuning is not None else None,
        "chroma_mean": num_list(chroma_mean, 4) if chroma_mean is not None else None,
        "chroma_std": num_list(chroma_std, 4) if chroma_std is not None else None,
        "tonnetz_mean": num_list(tonnetz_mean, 4) if tonnetz_mean is not None else None,
        "harmonic_ratio": num(h2 / total_hp, 4) if total_hp > 0 else None,
        "percussive_ratio": num(p2 / total_hp, 4) if total_hp > 0 else None,
        # spectrum and timbre
        "spectral_centroid_hz": num(np.mean(centroid), 2),
        "spectral_centroid_std_hz": num(np.std(centroid), 2),
        "spectral_bandwidth_hz": num(np.mean(bandwidth), 2),
        "spectral_bandwidth_std_hz": num(np.std(bandwidth), 2),
        "spectral_rolloff_hz": num(np.mean(rolloff), 2),
        "spectral_rolloff_std_hz": num(np.std(rolloff), 2),
        "spectral_flatness": num(np.mean(flatness), 5),
        "spectral_flatness_std": num(np.std(flatness), 5),
        "spectral_contrast_db": num_list(contrast.mean(axis=1), 3),
        "zero_crossing_rate": num(np.mean(zcr), 5),
        "zero_crossing_rate_std": num(np.std(zcr), 5),
        "band_energy_low": bands["low"],
        "band_energy_mid": bands["mid"],
        "band_energy_high": bands["high"],
        "mfcc_mean": num_list(mfcc.mean(axis=1), 3),
        "mfcc_std": num_list(mfcc.std(axis=1), 3),
        # level of the 22050 Hz mono mix
        "rms_mean": num(np.mean(rms), 5),
        "rms_std": num(np.std(rms), 5),
        "rms_db_mean": num(loud.mean(), 2) if loud.size else None,
        "rms_dynamic_range_db": num(dynamic_range, 2),
        "crest_factor_db": num(crest, 2),
    }

    # the spectrum of silence is not a measurement
    if silent:
        for k in features:
            if k.startswith(("spectral_", "mfcc_", "zero_crossing_", "onset_strength_", "percussive_onset_")):
                features[k] = None

    data = {
        "beats": beat_times,
        "tempo_curve": {**tempo_curve, "window_seconds": num(size, 3), "bpm": tempo_points},
        "tempo_candidates": tempo_cands,
        "tonal_candidates": [{"tonic": k, "scale": s, "correlation": num(r, 3)} for r, k, s in cands[:5]],
        "energy_curve": {"window_seconds": num(size, 3), "rms_db": energy_points},
        "onset_curve": {"window_seconds": num(size, 3), "strength": onset_points},
        "band_edges_hz": {name: [lo, min(hi, sr / 2)] for name, lo, hi in BANDS},
        "frames": {"sample_rate": sr, "hop_length": HOP, "n_fft": N_FFT, "count": int(len(rms))},
    }

    return features, data, warnings


def analyze(path):
    """Decode a file and return the answer of the service."""

    started = time.monotonic()
    y = decode(path)
    features, data, warnings = compute(y)

    return {
        "engine": "librosa",
        "version": librosa.__version__,
        "elapsed_ms": int((time.monotonic() - started) * 1000),
        "audio_seconds": num(len(y) / SR, 3),
        "sample_rate": SR,
        "features": features,
        "data": data,
        "warnings": warnings,
    }


def warm_up():
    """Compile the numba kernels of librosa on three seconds of noise."""

    rng = np.random.default_rng(0)
    compute((0.1 * rng.standard_normal(SR * 3)).astype(np.float32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    args = parser.parse_args()
    print(json.dumps(analyze(args.file), indent=2, allow_nan=False))

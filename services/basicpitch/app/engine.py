"""Basic Pitch (Spotify, ICASSP 2022) on ONNX Runtime: notes, MIDI and note statistics."""

import io
import subprocess
import time
from importlib.metadata import version

import numpy as np

RATE = 22050
MODEL = "basic-pitch-icassp-2022"
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KEY_METHOD = "krumhansl_schmuckler_on_transcribed_notes"
KEY_MIN_NOTES = 24

# Krumhansl-Kessler key profiles (Krumhansl 1990), tonic first.
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


class AudioError(Exception):
    pass


def decode(path, max_seconds, timeout):
    """Decode the first audio stream to mono float32 at 22050 Hz, at most max_seconds."""
    try:
        p = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
            "-i", str(path), "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-ac", "1", "-ar", str(RATE), "-t", str(max_seconds + 1),
            "-f", "f32le", "pipe:1"], stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=timeout, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise AudioError("Audio cannot be decoded or decode timed out") from exc
    audio = np.frombuffer(p.stdout, dtype="<f4")
    if audio.size > max_seconds * RATE:
        raise AudioError("Audio exceeds maximum duration")
    if not audio.size or not np.isfinite(audio).all():
        raise AudioError("Empty or invalid audio")
    return audio


def note_name(midi):
    """MIDI number to a name, 60 is C4."""
    return f"{PITCH_CLASSES[midi % 12]}{midi // 12 - 1}"


def rnd(value, digits=4):
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def estimate_key(hist):
    """Correlate a 12 bin pitch class histogram with the 24 Krumhansl-Kessler profiles."""
    if not np.isfinite(hist).all() or np.std(hist) == 0:
        return None
    scores = []
    for tonic in range(12):
        for scale, profile in (("major", MAJOR), ("minor", MINOR)):
            r = np.corrcoef(hist, np.roll(profile, tonic))[0, 1]
            scores.append((float(r), PITCH_CLASSES[tonic], scale))
    if not all(np.isfinite(s[0]) for s in scores):
        return None
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    return {"key": best[1], "scale": best[2], "correlation": rnd(best[0]),
            "second_key": second[1], "second_scale": second[2], "second_correlation": rnd(second[0]),
            "method": KEY_METHOD}


def stats(notes, duration):
    """Aggregate (start, end, pitch, amplitude, bends) note events. Unknown values are None."""
    out = {
        "note_count": len(notes),
        "notes_per_second": rnd(len(notes) / duration) if duration > 0 else None,
        "pitch_min_midi": None, "pitch_max_midi": None, "pitch_min_note": None, "pitch_max_note": None,
        "pitch_range_semitones": None, "pitch_mean_midi": None, "pitch_median_midi": None,
        "pitch_std_semitones": None, "pitch_mean_weighted_midi": None,
        "pitch_class_histogram": None, "pitch_class_top": None, "register_share": None,
        "note_duration_mean": None, "note_duration_median": None, "amplitude_mean": None,
        "polyphony_mean": None, "polyphony_max": None, "note_coverage": None,
        "pitch_bend_share": None, "pitch_bend_range_mean_semitones": None, "key_estimate": None,
    }
    if not notes:
        return out

    starts = np.array([n[0] for n in notes], dtype=np.float64)
    ends = np.array([n[1] for n in notes], dtype=np.float64)
    pitches = np.array([n[2] for n in notes], dtype=np.int64)
    amps = np.array([n[3] for n in notes], dtype=np.float64)
    lengths = np.clip(ends - starts, 0.0, None)
    total = float(lengths.sum())

    out.update({
        "pitch_min_midi": int(pitches.min()), "pitch_max_midi": int(pitches.max()),
        "pitch_min_note": note_name(int(pitches.min())), "pitch_max_note": note_name(int(pitches.max())),
        "pitch_range_semitones": int(pitches.max() - pitches.min()),
        "pitch_mean_midi": rnd(pitches.mean(), 2), "pitch_median_midi": rnd(np.median(pitches), 1),
        "pitch_std_semitones": rnd(pitches.std(), 2),
        "note_duration_mean": rnd(lengths.mean()), "note_duration_median": rnd(np.median(lengths)),
        "amplitude_mean": rnd(amps.mean()),
    })

    if total > 0:
        hist = np.bincount(pitches % 12, weights=lengths, minlength=12) / total
        out["pitch_class_histogram"] = [rnd(v) for v in hist]
        out["pitch_class_top"] = [PITCH_CLASSES[i] for i in np.argsort(-hist, kind="stable")[:3]]
        out["pitch_mean_weighted_midi"] = rnd(float((pitches * lengths).sum() / total), 2)
        out["register_share"] = {
            "low": rnd(lengths[pitches < 48].sum() / total),
            "mid": rnd(lengths[(pitches >= 48) & (pitches < 72)].sum() / total),
            "high": rnd(lengths[pitches >= 72].sum() / total),
        }
        if len(notes) >= KEY_MIN_NOTES:
            out["key_estimate"] = estimate_key(hist)

        # sweep over note starts and ends: how many notes sound together
        times = np.concatenate([starts, ends])
        steps = np.concatenate([np.ones(len(starts)), -np.ones(len(ends))])
        order = np.lexsort((steps, times))  # ends before starts at the same time
        times, active = times[order], np.cumsum(steps[order])
        spans = np.diff(times)
        sounding = float(spans[active[:-1] > 0].sum())
        if sounding > 0:
            out["polyphony_mean"] = rnd(total / sounding, 3)
            out["polyphony_max"] = int(active.max())
            if duration > 0:
                out["note_coverage"] = rnd(min(1.0, sounding / duration))

    # Bends are in thirds of a semitone, one value per model frame of the note.
    # Upstream bends carry a constant offset and flicker by one bin on steady
    # tones, so a note counts as bent only when its bend moves a whole semitone.
    spans = []
    for n in notes:
        bends = n[4]
        if bends is None or len(bends) == 0:
            continue
        b = np.asarray(bends, dtype=np.float64)
        spans.append(float(b.max() - b.min()) / 3.0)
    if spans:
        spans = np.array(spans)
        out["pitch_bend_share"] = rnd(float((spans >= 1.0).mean()))
        out["pitch_bend_range_mean_semitones"] = rnd(spans.mean())
    return out


class Engine:
    def __init__(self, threads, batch):
        import onnxruntime as ort
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch import inference, note_creation
        from basic_pitch.constants import AUDIO_N_SAMPLES, FFT_HOP

        # The model file ships inside the basic-pitch wheel: nothing is downloaded.
        path = build_icassp_2022_model_path(FilenameSuffix.onnx)
        # onnxruntime 1.32 ships a telemetry client: nothing about tracks may leave the container
        ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.inference, self.notes = inference, note_creation
        self.window, self.hop_fft = AUDIO_N_SAMPLES, FFT_HOP
        self.batch = batch
        self.version = version("basic-pitch")
        self.runtime = "onnxruntime " + ort.__version__
        # warm up and check the graph is the one the package expects
        out = self.run(np.zeros((1, AUDIO_N_SAMPLES, 1), dtype=np.float32))
        if out["note"].shape[2] != 88 or out["onset"].shape[2] != 88 or out["contour"].shape[2] != 264:
            raise RuntimeError("Unexpected Basic Pitch model outputs")

    def run(self, x):
        """One batch of windows, the same tensor names basic_pitch.inference.Model uses."""
        note, onset, contour = self.session.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
            {"serving_default_input_2:0": x})
        return {"note": note, "onset": onset, "contour": contour}

    def infer(self, audio):
        """basic_pitch.inference.run_inference on decoded samples, windows batched."""
        frames = 30  # overlapping frames, as upstream
        overlap = frames * self.hop_fft
        hop = self.window - overlap
        padded = np.concatenate([np.zeros(overlap // 2, dtype=np.float32), audio])
        output = {"note": [], "onset": [], "contour": []}
        chunk = []

        def flush():
            if chunk:
                for k, v in self.run(np.stack(chunk).astype(np.float32, copy=False)).items():
                    output[k].append(v)
                chunk.clear()

        for window, _ in self.inference.window_audio_file(padded, hop):
            chunk.append(window)
            if len(chunk) == self.batch:
                flush()
        flush()
        return {k: self.inference.unwrap_output(np.concatenate(v), len(audio), frames) for k, v in output.items()}

    def analyze(self, path, max_seconds, timeout, onset_threshold=0.5, frame_threshold=0.3,
                minimum_note_ms=127.7, minimum_frequency=None, maximum_frequency=None,
                melodia_trick=True, multiple_pitch_bends=False, notes=True, bends=False, midi=True):
        import base64

        started = time.monotonic()
        audio = decode(path, max_seconds, timeout)
        duration = len(audio) / RATE
        output = self.infer(audio)
        if any(v is None or not np.isfinite(v).all() for v in output.values()):
            raise RuntimeError("Unexpected model output")

        min_len = int(np.round(minimum_note_ms / 1000 * (RATE / self.hop_fft)))
        midi_data, events = self.notes.model_output_to_notes(
            output, onset_thresh=onset_threshold, frame_thresh=frame_threshold, min_note_len=min_len,
            min_freq=minimum_frequency, max_freq=maximum_frequency,
            multiple_pitch_bends=multiple_pitch_bends, melodia_trick=melodia_trick)
        events = sorted(((float(s), float(e), int(p), float(a), b) for s, e, p, a, b in events),
                        key=lambda n: (n[0], n[2], n[1]))

        result = {
            "model": MODEL, "version": self.version, "backend": "onnx", "runtime": self.runtime,
            "sample_rate": RATE, "duration": round(duration, 3),
            "params": {
                "onset_threshold": onset_threshold, "frame_threshold": frame_threshold,
                "minimum_note_ms": minimum_note_ms, "minimum_frequency": minimum_frequency,
                "maximum_frequency": maximum_frequency, "melodia_trick": melodia_trick,
                "multiple_pitch_bends": multiple_pitch_bends,
            },
            "pitch_classes": PITCH_CLASSES,
            "stats": stats(events, duration),
        }
        if notes:
            result["notes"] = [
                {"start": round(s, 4), "end": round(e, 4), "pitch": p, "amplitude": round(a, 4),
                 **({"bends": [int(v) for v in b]} if bends and b is not None else {})}
                for s, e, p, a, b in events]
        if midi and events:
            buf = io.BytesIO()
            midi_data.write(buf)
            result["midi_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        result["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        return result

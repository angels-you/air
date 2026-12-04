import csv
import hashlib
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np

RATE = 32000
CLASSES = 527
DIM = 2048
MODEL = "Cnn14_mAP=0.431"
CHECKPOINT = MODEL + ".pth"
LABELS = "class_labels_indices.csv"
# panns_inference reads the label map from ~/panns_data when it is imported
DATA = Path.home() / "panns_data"
# classes with a score per window in the answer: where voices enter and leave
TIMELINE = ("Speech", "Singing", "Music")


class AudioError(Exception):
    pass


def decode(path, max_seconds, timeout):
    # Limit decoded data even for compressed files or bogus duration metadata.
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


def windows(audio, seconds):
    size = RATE * seconds
    for start in range(0, len(audio), size):
        chunk = audio[start:start + size]
        # Pad only short tail clips; avoid reflection/pooling failures.
        yield start, len(chunk), np.pad(chunk, (0, max(0, RATE - len(chunk))))


def ranked(mean, peak, labels, top_k):
    return [{"index": int(i), "id": labels[i][0], "label": labels[i][1],
             "score": round(float(mean[i]), 5), "max": round(float(peak[i]), 5)}
            for i in np.argsort(-mean, kind="stable")[:top_k]]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Engine:
    def __init__(self, device, threads):
        labels, checkpoint = DATA / LABELS, DATA / CHECKPOINT
        # Never let panns_inference fetch the label map at import time.
        if not labels.is_file() or not checkpoint.is_file():
            raise RuntimeError(f"{LABELS} and {CHECKPOINT} must be in {DATA}")
        import torch
        from panns_inference.models import Cnn14
        self.torch = torch
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
            raise RuntimeError("PANNS_DEVICE is invalid or CUDA is unavailable")
        self.device = device
        with labels.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != CLASSES or any(int(r["index"]) != i for i, r in enumerate(rows)):
            raise RuntimeError("Invalid AudioSet label map")
        self.labels = [(r["mid"], r["display_name"]) for r in rows]
        names = [r["display_name"] for r in rows]
        self.timeline = [(name, names.index(name)) for name in TIMELINE]
        model = Cnn14(sample_rate=RATE, window_size=1024, hop_size=320,
                      mel_bins=64, fmin=50, fmax=14000, classes_num=CLASSES)
        # Official checkpoint staged at build time; never load user files.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        del state
        self.model = model.to(device).eval()
        self.version = sha256(checkpoint)[:12]
        self.packages = {"panns_inference": metadata.version("panns-inference"),
                         "torch": torch.__version__}

    def infer(self, audio):
        torch = self.torch
        with torch.inference_mode():
            tensor = torch.from_numpy(np.array(audio, dtype=np.float32, copy=True))[None].to(self.device)
            out = self.model(tensor, None)
            return (out["clipwise_output"][0].cpu().numpy(), out["embedding"][0].cpu().numpy())

    def analyze(self, path, top_k, embedding, segments, segment_top_k, max_seconds, window_seconds, timeout):
        audio = decode(path, max_seconds, timeout)
        score_sum = np.zeros(CLASSES, dtype=np.float64)
        score_max = np.zeros(CLASSES, dtype=np.float64)
        vector_sum = np.zeros(DIM, dtype=np.float64)
        starts, ends, details = [], [], []
        track = [[] for _ in self.timeline]
        for start, length, chunk in windows(audio, window_seconds):
            scores, vector = self.infer(chunk)
            if scores.shape != (CLASSES,) or vector.shape != (DIM,) or not np.isfinite(scores).all() or not np.isfinite(vector).all():
                raise RuntimeError("Unexpected model output")
            score_sum += scores * length
            score_max = np.maximum(score_max, scores)
            vector_sum += vector * length
            starts.append(round(start / RATE, 3))
            ends.append(round((start + length) / RATE, 3))
            for values, (_, index) in zip(track, self.timeline):
                values.append(round(float(scores[index]), 4))
            if segments:
                details.append({"start": starts[-1], "end": ends[-1],
                                "tags": ranked(scores, scores, self.labels, segment_top_k)})
        mean = score_sum / len(audio)
        result = {"model": MODEL, "version": self.version, "packages": self.packages,
                  "device": self.device, "sample_rate": RATE,
                  "duration": round(len(audio) / RATE, 3), "window_seconds": window_seconds,
                  "window_count": len(starts), "aggregation": "duration_weighted_mean",
                  "score_type": "sigmoid",
                  "tags": ranked(mean, score_max, self.labels, top_k),
                  # every class: mean over windows (weighted by length) and max over windows
                  "classes": {"ids": [m for m, _ in self.labels],
                              "labels": [n for _, n in self.labels],
                              "mean": [round(float(v), 5) for v in mean],
                              "max": [round(float(v), 5) for v in score_max]},
                  "timeline": {"starts": starts, "ends": ends,
                               "scores": {name: values for values, (name, _) in zip(track, self.timeline)}},
                  "embedding_dim": DIM}
        if embedding:
            result["embedding"] = [float(v) for v in (vector_sum / len(audio)).astype(np.float32)]
        if segments:
            result["segments"] = details
        return result

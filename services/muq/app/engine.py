"""Model loading and inference of MuQ and MuQ-MuLan (muq 0.1.0).

Memory is bounded by the window: a track is cut into fixed windows that
go through the model a few at a time; only one mean vector per window is
kept.
"""

import json
import os

import numpy as np
import torch

from . import weights

RATE = 24000  # both models take 24 kHz mono
MIN_SECONDS = 1.0  # shorter audio has too few frames to say anything


class BadOutput(Exception):
    """The model returned NaN or Inf."""


def unit(x: np.ndarray) -> np.ndarray:
    """L2 normalize the last axis."""
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or not (n > 0).all():
        raise BadOutput("non-finite or zero vector")

    return (x / n).astype(np.float32)


def windows(total: int, size: int, minimum: int) -> list:
    """[start, end) of consecutive windows; a tail shorter than minimum is dropped unless it is all there is."""
    out = []
    for start in range(0, total, size):
        end = min(start + size, total)
        if end - start < minimum and out:
            break

        out.append((start, end))

    return out


class Engine:
    """The models in memory."""

    def __init__(self):
        self.device = os.getenv("MUQ_DEVICE", "cpu").lower()
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device not in ("cpu", "cuda"):
            raise RuntimeError("MUQ_DEVICE must be cpu, cuda or auto")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("MUQ_DEVICE=cuda but cuda is not available")

        self.threads = int(os.getenv("MUQ_THREADS", "4"))
        torch.set_num_threads(self.threads)

        self.names = [n.strip() for n in os.getenv("MUQ_MODELS", "muq,mulan").split(",") if n.strip()]
        if not self.names or not set(self.names) <= {"muq", "mulan"}:
            raise RuntimeError("MUQ_MODELS must be muq, mulan or both")

        self.layer = int(os.getenv("MUQ_LAYER", "-1"))
        self.muq_window = float(os.getenv("MUQ_WINDOW_SECONDS", "10"))
        self.batch = max(1, int(os.getenv("MUQ_BATCH", "1")))
        self.texts = {}  # prompt -> unit vector, embedded once per process
        self.texts_max = int(os.getenv("MUQ_TEXT_CACHE", "20000"))

        root = weights.models_dir()
        need = ["muq"] + (["mulan", "text"] if "mulan" in self.names else [])
        lost = weights.missing(root, need)
        if lost:
            raise RuntimeError("weights missing, run python -m app.download: " + ", ".join(lost))

        # mulan first: its load peaks higher (base towers + checkpoint)
        self.mulan = self.load_mulan(root) if "mulan" in self.names else None
        self.muq = self.load_muq(root) if "muq" in self.names else None

    def load_muq(self, root: str):
        """MuQ from its folder."""
        from muq import MuQ

        model = MuQ.from_pretrained(weights.path(root, "muq"), local_files_only=True)
        return model.to(self.device).float().eval()

    def load_mulan(self, root: str):
        """MuQ-MuLan from its folder; the towers it is built on come from local folders too."""
        from muq import MuQMuLan

        folder = weights.path(root, "mulan")
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)

        # upstream names hub repos here; the folders keep the build offline and pinned
        cfg["audio_model"]["name"] = weights.path(root, "muq")
        cfg["text_model"]["name"] = weights.path(root, "text")

        model = MuQMuLan(cfg)
        state = torch.load(os.path.join(folder, "pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)
        del state

        self.clip = int(round(float(cfg["mulan"]["clip_secs"]) * RATE))
        return model.to(self.device).float().eval()

    def tensor(self, parts: list) -> torch.Tensor:
        """Equal length windows as one batch."""
        return torch.from_numpy(np.stack(parts)).to(self.device)

    def embed_muq(self, wave: np.ndarray, segments: bool) -> dict:
        """Mean of the hidden states of one layer over all frames of the track."""
        size = int(self.muq_window * RATE)
        spans = windows(len(wave), size, int(MIN_SECONDS * RATE))

        total, frames, layers, index = None, 0, None, None
        per = []
        with torch.inference_mode():
            for start, end in spans:
                x = self.tensor([wave[start:end]])
                states = self.muq(x, output_hidden_states=True).hidden_states
                layers = len(states)
                index = self.layer if self.layer >= 0 else layers + self.layer
                if not 0 <= index < layers:
                    raise RuntimeError(f"MUQ_LAYER {self.layer} out of range, the model has {layers} states")

                h = states[index][0].float()  # [frames, dim]
                del states
                s = h.sum(dim=0).double().cpu().numpy()
                total = s if total is None else total + s
                frames += h.shape[0]
                if segments:
                    per.append(h.mean(dim=0).cpu().numpy())

        vector = unit((total / frames).astype(np.float32))
        out = {
            "model": weights.REPOS["muq"]["id"],
            "revision": weights.REPOS["muq"]["revision"],
            "layer": index,
            "layers": layers,
            "dimensions": int(vector.shape[0]),
            "normalized": True,
            "pooling": "mean_pooling",
            "window_seconds": self.muq_window,
            "windows": len(spans),
            "frames": frames,
            "analyzed_seconds": round(spans[-1][1] / RATE, 3),
            "vector": vector.tolist(),
        }
        if segments:
            out["segments"] = [
                {"start": round(a / RATE, 3), "end": round(b / RATE, 3), "vector": unit(v).tolist()} for (a, b), v in zip(spans, per)
            ]

        return out

    def embed_mulan(self, wave: np.ndarray, segments: bool) -> dict:
        """Mean of the unit audio latents of the 10 s clips, as upstream does, then unit again."""
        size = self.clip
        spans = windows(len(wave), size, int(MIN_SECONDS * RATE))

        parts = []
        for start, end in spans:
            part = wave[start:end]
            if len(part) < size:
                # upstream fills the last clip with the start of the track
                part = np.concatenate([part, np.resize(wave, size - len(part))])
            parts.append(part)

        latents = []
        with torch.inference_mode():
            for i in range(0, len(parts), self.batch):
                x = self.tensor(parts[i : i + self.batch])
                latents.append(self.mulan.mulan_module.get_audio_latents(x).float().cpu().numpy())

        latents = unit(np.concatenate(latents))
        vector = unit(latents.mean(axis=0))
        near = latents @ vector  # how alike the clips and the track are
        out = {
            "clips": latents,  # for the tags, removed before the answer
            "cohesion": {"mean": round(float(near.mean()), 4), "min": round(float(near.min()), 4)},
            "model": weights.REPOS["mulan"]["id"],
            "revision": weights.REPOS["mulan"]["revision"],
            "dimensions": int(vector.shape[0]),
            "normalized": True,
            "pooling": "mean_pooling",
            "window_seconds": size / RATE,
            "windows": len(spans),
            "analyzed_seconds": round(spans[-1][1] / RATE, 3),
            "vector": vector.tolist(),
        }
        if segments:
            out["segments"] = [
                {"start": round(a / RATE, 3), "end": round(b / RATE, 3), "vector": v.tolist()} for (a, b), v in zip(spans, latents)
            ]

        return out

    def embed_texts(self, texts: list) -> np.ndarray:
        """Unit text latents of the MuQ-MuLan space, cached by text.

        One text per forward: upstream mean pools over the padded positions
        of a batch, so a batched vector would depend on its neighbours.
        """
        out = []
        with torch.inference_mode():
            for t in texts:
                v = self.texts.get(t)
                if v is None:
                    v = unit(self.mulan(texts=[t]).float().cpu().numpy()[0])
                    if len(self.texts) >= self.texts_max:
                        self.texts.pop(next(iter(self.texts)))
                    self.texts[t] = v
                out.append(v)

        return np.stack(out)

    def score(self, clips: np.ndarray, track: np.ndarray, sets: dict) -> dict:
        """Cosine similarity of the track vector and every label prompt.

        support is the share of the 10 s clips that have the label in the
        top 3 of its set: how much of the track agrees with the tag.
        """
        out = {}
        for name, pairs in sets.items():
            vectors = self.embed_texts([prompt for _, prompt in pairs])
            sims = vectors @ track
            per = clips @ vectors.T  # [clips, labels]
            k = min(3, len(pairs))
            best = np.argsort(-per, axis=1)[:, :k]
            hits = np.bincount(best.ravel(), minlength=len(pairs)) / len(clips)
            out[name] = [
                {"label": label, "score": round(float(s), 4), "support": round(float(h), 3)}
                for (label, _), s, h in zip(pairs, sims, hits)
            ]

        return out

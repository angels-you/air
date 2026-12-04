"""musicnn inference: the upstream architecture and checkpoints, loaded once.

The upstream extractor (musicnn/extractor.py) rebuilds the TensorFlow graph
and restores the checkpoint on every call. Here every model keeps its own
graph and session for the life of the process; the front end and the
windowing are the ones of the upstream extractor, so the numbers are the same.
"""
import os
from importlib import metadata
from pathlib import Path

import librosa
import numpy as np
import tensorflow as tf

import musicnn
from musicnn import configuration as config
from musicnn import models

# musicnn is TensorFlow 1 graph code
tf.compat.v1.disable_eager_execution()

# models with the musicnn front end; the vgg ones have no penultimate layer
SUPPORTED = ("MTT_musicnn", "MSD_musicnn", "MSD_musicnn_big")
DATASETS = {"MTT": "MagnaTagATune", "MSD": "Million Song Dataset"}

SR = config.SR
# the models were trained on 3 second patches: 187 frames
FRAMES = int(librosa.time_to_frames(3, sr=SR, n_fft=config.FFT_SIZE, hop_length=config.FFT_HOP)) + 1
WINDOW_SECONDS = FRAMES * config.FFT_HOP / SR
MIN_SAMPLES = (FRAMES - 1) * config.FFT_HOP


def library_version():
    """Version of the installed musicnn package."""
    try:
        return metadata.version("musicnn")
    except metadata.PackageNotFoundError:
        return "unknown"


def checkpoint(name):
    """Checkpoint prefix of a model inside the musicnn package, None when absent.

    Upstream saves the checkpoint with an empty name: the files are
    <model>/.index and <model>/.data-00000-of-00001 and the prefix is "<model>/".
    """
    directory = Path(musicnn.__file__).resolve().parent / name
    if (directory / ".index").is_file():
        return str(directory) + os.sep
    indexes = sorted(directory.glob("*.index"))
    if len(indexes) == 1:
        return str(indexes[0])[: -len(".index")]
    return None


class Model:
    """One musicnn model with its graph and session."""

    def __init__(self, name, threads=4, batch=8):
        if name not in SUPPORTED:
            raise ValueError(f"unknown model {name}")
        prefix = checkpoint(name)
        if prefix is None:
            raise RuntimeError(f"no checkpoint of {name} in the musicnn package")

        self.name = name
        self.dataset = DATASETS[name[:3]]
        self.labels = list(config.MTT_LABELS if name.startswith("MTT") else config.MSD_LABELS)
        self.batch = batch
        self.graph = tf.Graph()
        with self.graph.as_default():
            with tf.name_scope("model"):
                self.x = tf.compat.v1.placeholder(tf.float32, [None, FRAMES, config.N_MELS])
                self.training = tf.compat.v1.placeholder(tf.bool)
                outputs = models.define_model(self.x, self.training, name, len(self.labels))
                self.scores = tf.nn.sigmoid(outputs[0])
                self.penultimate = outputs[-1]
            saver = tf.compat.v1.train.Saver()
        self.dimensions = int(self.penultimate.shape[-1])

        options = tf.compat.v1.ConfigProto(
            intra_op_parallelism_threads=threads, inter_op_parallelism_threads=1, device_count={"GPU": 0}
        )
        self.session = tf.compat.v1.Session(graph=self.graph, config=options)
        try:
            saver.restore(self.session, prefix)
        except Exception:
            self.session.close()
            raise

    def run(self, patches):
        """Taggram (windows, tags) and penultimate activations (windows, dimensions)."""
        scores, vectors = [], []
        for start in range(0, len(patches), self.batch):
            s, v = self.session.run(
                [self.scores, self.penultimate],
                {self.x: patches[start : start + self.batch], self.training: False},
            )
            scores.append(s)
            vectors.append(v)
        taggram = np.concatenate(scores, axis=0)
        penultimate = np.concatenate(vectors, axis=0)
        if not np.isfinite(taggram).all() or not np.isfinite(penultimate).all():
            raise RuntimeError("non-finite model output")
        return taggram, penultimate

    def predict(self, patches, embedding=True, taggram=False):
        """Per tag statistics over the windows and the mean pooled embedding."""
        scores, penultimate = self.run(patches)
        mean, peak, low, std = scores.mean(axis=0), scores.max(axis=0), scores.min(axis=0), scores.std(axis=0)
        out = {
            "model": self.name,
            "dataset": self.dataset,
            "score_type": "sigmoid_tag_activation",
            "tags": [
                {
                    "tag": label,
                    "mean": round(float(mean[i]), 6),
                    "max": round(float(peak[i]), 6),
                    "min": round(float(low[i]), 6),
                    "std": round(float(std[i]), 6),
                }
                for i, label in enumerate(self.labels)
            ],
        }
        if embedding:
            vector = penultimate.mean(axis=0).astype(np.float64)
            norm = float(np.linalg.norm(vector))
            out["embedding_layer"] = "penultimate"
            out["embedding_aggregation"] = "mean_pooling"
            out["embedding_dim"] = int(vector.size)
            out["embedding_norm"] = round(norm, 6)
            if norm > 0:
                out["embedding"] = [float(v) for v in (vector / norm).astype(np.float32)]
                out["embedding_normalized"] = True
        if taggram:
            out["taggram"] = np.round(scores.astype(np.float64), 4).tolist()
        return out

    def close(self):
        """Free the session."""
        self.session.close()


def preprocess(audio):
    """Log-mel patches of the upstream extractor: 3 s windows, no overlap.

    The tail shorter than a window is not analyzed, as upstream. Returns the
    patches (windows, 187, 96) and the start of every window in seconds.
    """
    audio = np.asarray(audio, dtype=np.float32)
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SR, hop_length=config.FFT_HOP, n_fft=config.FFT_SIZE, n_mels=config.N_MELS
    ).T
    # upstream stores the spectrogram as float16 and compresses it in float32
    mel = np.log10(10000.0 * np.minimum(mel, 65504.0).astype(np.float16).astype(np.float32) + 1.0)
    starts = list(range(0, mel.shape[0] - FRAMES + 1, FRAMES))
    if not starts:
        raise ValueError("audio shorter than one window")
    patches = np.stack([mel[i : i + FRAMES] for i in starts]).astype(np.float32)
    return patches, [round(i * config.FFT_HOP / SR, 3) for i in starts]


def warm(models):
    """One silent window through the front end and every model."""
    patches, _ = preprocess(np.zeros(MIN_SAMPLES + SR, dtype=np.float32))
    for model in models:
        model.run(patches)

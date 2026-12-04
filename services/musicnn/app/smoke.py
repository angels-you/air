"""Checkpoint and inference smoke test, run in the Docker build: it fails the
build when TensorFlow, the musicnn package and the weights do not fit."""
import argparse

import numpy as np

from .inference import SR, Model, preprocess

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="MSD_musicnn,MTT_musicnn")
    args = parser.parse_args()
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(SR * 7) / SR)).astype(np.float32)
    patches, starts = preprocess(tone)
    assert len(patches) == 2 and starts == [0.0, 2.992], starts
    for name in args.models.split(","):
        m = Model(name)
        try:
            out = m.predict(patches, embedding=True, taggram=True)
            assert len(out["tags"]) == 50
            assert all(0 <= t["min"] <= t["mean"] <= t["max"] <= 1 for t in out["tags"])
            assert out["embedding_dim"] == len(out["embedding"]) == (500 if name.endswith("_big") else 200)
            assert abs(float(np.linalg.norm(out["embedding"])) - 1) < 1e-4
            assert len(out["taggram"]) == len(patches)
            print(name, "OK")
        finally:
            m.close()

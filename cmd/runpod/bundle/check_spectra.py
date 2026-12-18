"""Run inside the worker image to check framing, filter bank and numeric error."""
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from allin1_infer.spectrogram import STEM_NAMES, Signal, build_spec_processor
from spectra import Spectra


def check():
    frontend = Spectra("cuda" if torch.cuda.is_available() else "cpu")
    reference = build_spec_processor()
    rng = np.random.default_rng(42)
    for size in (441, 442, 44100, 441 * 4096 + 1):
        data = rng.integers(-32768, 32768, size, dtype=np.int16)
        expected = reference(Signal(data, sample_rate=44100))
        np.testing.assert_allclose(frontend.process(data), expected, atol=2e-5, rtol=1e-5)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        stems = {k: folder / (k + ".wav") for k in STEM_NAMES}
        for i, path in enumerate(stems.values()):
            sf.write(path, np.full((5000, 2), i * 3000, dtype=np.int16), 44100)
        frontend.save(stems, folder)
        expected = np.stack([reference(Signal(p, num_channels=1)) for p in stems.values()])
        np.testing.assert_allclose(np.load(folder / "audio.npy"), expected, atol=2e-5, rtol=1e-5)
    print("spectra OK", frontend.window.device)


if __name__ == "__main__":
    check()

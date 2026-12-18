"""Batched equivalent of the pinned All-In-One madmom frontend."""
import numpy as np
import torch
from allin1_infer.spectrogram import STEM_NAMES, Signal, build_spec_processor


class Spectra:
    """Reuse madmom's filter bank and window for 44.1 kHz PCM16 stems."""

    def __init__(self, device):
        chain = build_spec_processor()
        chain(Signal(np.zeros(2048, dtype=np.int16), sample_rate=44100))
        self.window = torch.as_tensor(chain[1].fft_window, device=device, dtype=torch.float32)
        self.bank = torch.as_tensor(np.asarray(chain[2].filterbank), device=device, dtype=torch.float32)

    @torch.inference_mode()
    def process(self, samples):
        if samples.dtype != np.int16 or samples.ndim != 1 or not len(samples):
            raise ValueError("expected mono PCM16")
        wave = torch.as_tensor(samples, device=self.window.device, dtype=torch.float32)
        # Frame centers are 0, 441, ... strictly before the end of the signal.
        frames = torch.nn.functional.pad(wave, (1024, 1023)).unfold(0, 2048, 441)
        features = []
        for block in frames.split(4096):
            magnitude = torch.fft.rfft(block * self.window)[:, :1024].abs()
            features.append(torch.log10(1 + magnitude @ self.bank))
        return torch.cat(features).cpu().numpy()

    def save(self, stems, directory):
        directory.mkdir(parents=True, exist_ok=True)
        features = []
        for name in STEM_NAMES:
            signal = Signal(stems[name], num_channels=1)
            if signal.sample_rate != 44100:
                raise ValueError("expected 44100 Hz")
            features.append(self.process(np.asarray(signal)))
        # All-In-One discovers the per-request cache by StemsInput.identifier.
        np.save(directory / "audio.npy", np.stack(features), allow_pickle=False)

"""SongFormer in memory: the two music encoders it reads (MuQ and
MusicFM) and the structure model, loaded once from local folders.

The inference follows src/SongFormer/infer/infer.py of the upstream
repository, which only runs on CUDA and as a batch job: a track is cut
into windows; every window goes through both encoders whole and again in
30 s pieces; the four embeddings are joined and the model answers frame
logits (8.333 frames a second) from which the sections are picked.
"""

import math
import os
import sys
import time
import types

import numpy as np
import torch

from . import weights

RATE = 24000  # both encoders take 24 kHz mono
FRAME_RATE = 8.333  # frames a second of the logits
CLASSES = 128
DATASET = "SongForm-HX-8Class"  # the label set of the released checkpoint
PIECE = 30  # seconds of the short pieces
LAYER = 10  # hidden state of both encoders the model was trained on
UPSTREAM_WINDOW = 420  # seconds: the window of the upstream inference, for a GPU
CPU_WINDOW = 60  # on a CPU: time and memory grow faster than the window
MIN_SECONDS = 10.0  # under it there is no structure to speak of

CONFORMER = "facebook/wav2vec2-conformer-rope-large-960h-ft"

# the names of the model for two section types of AIR (models/section in
# the Go code); its other labels are section types as they are
NAMES = {"inst": "instrumental", "pre-chorus": "pre"}


def spans(total: int, window: int) -> list:
    """[start, end) of the windows over total samples; window in samples.
    A tail of 1024 samples or less is too short for the encoders."""
    out = []
    for start in range(0, total, window):
        end = min(start + window, total)
        if end - start > 1024:
            out.append((start, end))

    return out


def rules(msa: list) -> list:
    """rule_post_processing of the upstream inference: a first or last
    section under a second joins its neighbour, and a short repeat of the
    same label at either edge is one section. msa is [(time, label)] with
    a last (time, "end")."""
    if len(msa) <= 2:
        return msa

    result = list(msa)

    while len(result) > 2:
        if result[1][0] - result[0][0] < 1.0:
            result[0] = (result[0][0], result[1][1])
            result = [result[0]] + result[2:]
        else:
            break

    while len(result) > 2:
        if result[-1][0] - result[-2][0] < 1.0:
            result = result[:-2] + [result[-1]]
        else:
            break

    while len(result) > 2:
        if result[0][1] == result[1][1] and result[1][0] <= 10.0:
            result = [(result[0][0], result[0][1])] + result[2:]
        else:
            break

    while len(result) > 2:
        if result[-2][1] == result[-3][1] and result[-1][0] - result[-2][0] <= 10.0:
            result = result[:-2] + [result[-1]]
        else:
            break

    return result


def sections(msa: list, probs: np.ndarray, ids: dict, duration: float) -> list:
    """[(time, label)] with a last (time, "end") as segments, the labels
    as the section types of AIR.

    probs is [frames, classes], the softmax of the label logits. The
    confidence of a segment is the mean probability of its label over its
    frames: a score of the model, not a calibrated probability. The last
    end is the duration of the audio (the frames stop a fraction short).
    """
    out = []
    for i in range(len(msa) - 1):
        start, label = float(msa[i][0]), str(msa[i][1])
        end = float(msa[i + 1][0])
        if i == len(msa) - 2 or end > duration:
            end = duration
        if not end > start:
            continue

        seg = {"start": round(start, 3), "end": round(end, 3), "label": NAMES.get(label, label)}

        a, b = int(start * FRAME_RATE), max(int(start * FRAME_RATE) + 1, int(math.ceil(end * FRAME_RATE)))
        if label in ids and a < len(probs):
            p = float(np.mean(probs[a:b, ids[label]]))
            if math.isfinite(p):
                seg["confidence"] = round(p, 4)

        out.append(seg)

    return out


def upstream(code: str):
    """Puts the upstream code on the path. The model file imports msaf for
    its evaluation code only: a stub keeps that old package out."""
    for p in (os.path.join(code, "songformer"), code):
        if p not in sys.path:
            sys.path.insert(0, p)

    if "msaf" not in sys.modules:
        msaf, ev = types.ModuleType("msaf"), types.ModuleType("msaf.eval")

        def compute_results(*args, **kwargs):
            raise RuntimeError("msaf is not installed: evaluation is not part of the service")

        ev.compute_results = compute_results
        msaf.eval = ev
        sys.modules["msaf"], sys.modules["msaf.eval"] = msaf, ev


class Engine:
    """The models in memory."""

    def __init__(self):
        self.device = os.getenv("SONGFORMER_DEVICE", "cpu").lower()
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device not in ("cpu", "cuda"):
            raise RuntimeError("SONGFORMER_DEVICE must be cpu, cuda or auto")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("SONGFORMER_DEVICE=cuda but cuda is not available")

        self.threads = int(os.getenv("SONGFORMER_THREADS", "4"))
        torch.set_num_threads(self.threads)

        self.window = int(os.getenv("SONGFORMER_WINDOW_SECONDS") or (UPSTREAM_WINDOW if self.device == "cuda" else CPU_WINDOW))
        if self.window < PIECE or self.window > UPSTREAM_WINDOW or self.window % PIECE:
            raise RuntimeError(f"SONGFORMER_WINDOW_SECONDS must be a multiple of {PIECE} from {PIECE} to {UPSTREAM_WINDOW}")

        self.code = os.getenv("SONGFORMER_CODE", "/srv/upstream")
        self.revision = os.getenv("SONGFORMER_CODE_REVISION", "")

        root = weights.models_dir()
        lost = weights.missing(root)
        if lost:
            raise RuntimeError("weights missing, run python -m app.download: " + ", ".join(lost))

        upstream(self.code)

        self.muq = self.load_muq(root)
        self.musicfm = self.load_musicfm(root)
        self.model, self.config = self.load_model(root)

        from dataset.label2id import DATASET_ID_ALLOWED_LABEL_IDS, DATASET_LABEL_TO_DATASET_ID, LABEL_TO_ID

        self.dataset = DATASET_LABEL_TO_DATASET_ID[DATASET]
        self.ids = dict(LABEL_TO_ID)
        allowed = DATASET_ID_ALLOWED_LABEL_IDS[self.dataset]
        self.labels = [NAMES.get(k, k) for k in sorted((k for k, v in self.ids.items() if v in allowed), key=lambda k: self.ids[k])]

        mask = np.ones(CLASSES, dtype=bool)
        mask[allowed] = False
        self.mask = torch.tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0).unsqueeze(0)

    def load_muq(self, root: str):
        """MuQ from its folder."""
        from muq import MuQ

        model = MuQ.from_pretrained(weights.path(root, "muq"), local_files_only=True)
        return model.to(self.device).float().eval()

    def load_musicfm(self, root: str):
        """MusicFM from its folder. Upstream names a hub repository for the
        encoder configuration and unpickles the checkpoint; here the
        configuration is the local file and the checkpoint is read as
        plain tensors."""
        from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import Wav2Vec2ConformerConfig

        original = Wav2Vec2ConformerConfig.from_pretrained.__func__
        folder = weights.path(root, "conformer")

        def local(cls, name, *args, **kwargs):
            return original(cls, folder if name == CONFORMER else name, *args, **kwargs)

        Wav2Vec2ConformerConfig.from_pretrained = classmethod(local)
        try:
            from musicfm.model.musicfm_25hz import MusicFM25Hz

            model = MusicFM25Hz(is_flash=False, stat_path=weights.path(root, "musicfm", "msd_stats.json"), model_path=None)
        finally:
            Wav2Vec2ConformerConfig.from_pretrained = classmethod(original)

        state = torch.load(weights.path(root, "musicfm", "pretrained_msd.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict({k[6:]: v for k, v in state["state_dict"].items()}, strict=True)
        del state

        return model.to(self.device).float().eval()

    def load_model(self, root: str):
        """SongFormer: the averaged (EMA) weights of the checkpoint."""
        from ema_pytorch import EMA
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        from models.SongFormer import Model

        config = OmegaConf.load(os.path.join(self.code, "songformer", "configs", "SongFormer.yaml"))
        model = Model(config)

        ema = EMA(model, include_online_model=False)
        ema.load_state_dict(load_file(weights.path(root, "songformer", "SongFormer.safetensors"), device="cpu"))
        model.load_state_dict(ema.ema_model.state_dict())
        del ema

        return model.to(self.device).float().eval(), config

    def encode(self, audio: torch.Tensor):
        """Layer 10 of both encoders for one piece of audio."""
        x = audio.unsqueeze(0)
        muq = self.muq(x, output_hidden_states=True)["hidden_states"][LAYER]
        fm = self.musicfm.get_predictions(x)[1][LAYER]

        return muq, fm

    def logits(self, audio: torch.Tensor):
        """Frame logits of one window."""
        muq_whole, fm_whole = self.encode(audio)

        muq_pieces, fm_pieces = [], []
        pieces = spans(audio.shape[0], PIECE * RATE)
        if pieces == [(0, audio.shape[0])]:
            # a window of one piece: the same audio through the same
            # encoders, so the whole is the piece and is not computed twice
            muq_pieces, fm_pieces = [muq_whole], [fm_whole]
            pieces = []

        for start, end in pieces:
            m, f = self.encode(audio[start:end])
            muq_pieces.append(m)
            fm_pieces.append(f)

        parts = [torch.cat(fm_pieces, dim=1), torch.cat(muq_pieces, dim=1), fm_whole, muq_whole]
        shortest, longest = min(p.shape[1] for p in parts), max(p.shape[1] for p in parts)
        if longest - shortest > 4:
            raise RuntimeError(f"embedding lengths differ too much: {longest} and {shortest} frames")

        embedding = torch.cat([p[:, :shortest, :] for p in parts], dim=-1)
        del parts, muq_pieces, fm_pieces, muq_whole, fm_whole

        _, out = self.model.infer(
            input_embeddings=embedding,
            dataset_ids=torch.tensor([self.dataset], dtype=torch.long, device=self.device),
            label_id_masks=self.mask,
            with_logits=True,
        )

        return out["function_logits"][0].float().cpu(), out["boundary_logits"][0].float().cpu()

    def analyze(self, wave: np.ndarray) -> dict:
        """The sections of one track; wave is mono float32 at 24 kHz."""
        from postprocessing.functional import postprocess_functional_structure

        started = time.monotonic()
        duration = len(wave) / RATE
        # a copy: the decoded samples are a read-only view of the ffmpeg output
        audio = torch.from_numpy(np.array(wave, dtype=np.float32)).to(self.device)

        functions, boundaries = [], []
        with torch.inference_mode():
            for start, end in spans(audio.shape[0], self.window * RATE):
                f, b = self.logits(audio[start:end])

                # a window answers its own frames and no more
                n = min(math.ceil(self.window * FRAME_RATE), b.shape[0])
                functions.append(f[:n])
                boundaries.append(b[:n])

                if self.device == "cuda":
                    torch.cuda.empty_cache()

            function = torch.cat(functions, dim=0)
            boundary = torch.cat(boundaries, dim=0)
            if not bool(torch.isfinite(boundary).all()):
                raise RuntimeError("the model answered non-finite logits")

            msa = postprocess_functional_structure(
                {"function_logits": function.double().unsqueeze(0), "boundary_logits": boundary.double().unsqueeze(0)}, self.config
            )
            probs = torch.softmax(function.double(), dim=-1).numpy()

        if not msa or msa[-1][1] != "end":
            raise RuntimeError("the model answered no sections")

        return {
            "duration": round(duration, 3),
            "segments": sections(rules(msa), probs, self.ids, duration),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }

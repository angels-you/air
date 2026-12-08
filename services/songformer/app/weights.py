"""The pinned Hugging Face repositories of the service and their folders.

The folders are plain directories (no hub cache): the models are built
from them with no network access.
"""

import hashlib
import os

REPOS = {
    # SongFormer, the structure model itself. Weights CC BY 4.0.
    "songformer": {
        "id": "ASLP-lab/SongFormer",
        "revision": "a75880ed1b7375ac71860ec6c4fc9c899cf99515",
        "dir": "songformer",
        "files": ["SongFormer.safetensors"],
        "sha256": {"SongFormer.safetensors": "87f17bfbed37014c6af4314abd9eb6971a94e3a95e9fc70f9e5ee33bdacb487b"},
    },
    # MuQ, the first of the two music encoders it reads. Weights CC BY-NC 4.0.
    "muq": {
        "id": "OpenMuQ/MuQ-large-msd-iter",
        "revision": "0562a57814f6f8bbd9fdea0a25921a2fce1a841a",
        "dir": "muq-large-msd-iter",
        "files": ["config.json", "model.safetensors"],
        "sha256": {"model.safetensors": "273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6"},
    },
    # MusicFM, the second encoder. Weights MIT.
    "musicfm": {
        "id": "minzwon/MusicFM",
        "revision": "4513b38bc25ad1d227b1980819b9691ba97f4d87",
        "dir": "musicfm",
        "files": ["msd_stats.json", "pretrained_msd.pt"],
        "sha256": {
            "msd_stats.json": "c36c61ab10ca4d2e7fdfefc3fcc15205316bec276a06a47baa3641a62c546f22",
            "pretrained_msd.pt": "218b483a0256ddef736267425fabb166fd97008983696bb9270def464b47bded",
        },
    },
    # the encoder configuration MusicFM is built from; only config.json,
    # none of the weights of that repository. Apache-2.0.
    "conformer": {
        "id": "facebook/wav2vec2-conformer-rope-large-960h-ft",
        "revision": "6b36ef01c6443c67ae7ed0822876d091ab50e4aa",
        "dir": "wav2vec2-conformer",
        "files": ["config.json"],
        "sha256": {"config.json": "7a63cb5706c9a37483f1973a3c226d54eb504ce15cf62cb52637019540c8a75d"},
    },
}


def models_dir() -> str:
    """Folder of the weights."""
    return os.getenv("SONGFORMER_MODELS_DIR", "/models/songformer")


def path(root: str, name: str, file: str = "") -> str:
    """Folder of one repository, or one of its files."""
    return os.path.join(root, REPOS[name]["dir"], file) if file else os.path.join(root, REPOS[name]["dir"])


def missing(root: str) -> list:
    """Files of the pinned snapshots that are not on disk."""
    lost = []
    for name, repo in REPOS.items():
        for f in repo["files"]:
            p = path(root, name, f)
            if not os.path.isfile(p) or os.path.getsize(p) == 0:
                lost.append(p)

    return lost


def digest(p: str) -> str:
    """sha256 of a file."""
    h = hashlib.sha256()
    with open(p, "rb") as src:
        while chunk := src.read(8 << 20):
            h.update(chunk)

    return h.hexdigest()


def corrupt(root: str) -> list:
    """Weight files whose sha256 is not the pinned one (reads every file: slow)."""
    bad = []
    for name, repo in REPOS.items():
        for f, want in repo["sha256"].items():
            p = path(root, name, f)
            if os.path.isfile(p) and digest(p) != want:
                bad.append(p)

    return bad

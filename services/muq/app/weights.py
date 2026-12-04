"""The pinned Hugging Face repositories of the service and their folders.

The folders are plain directories (no hub cache): the models are built
from them with no network access. The folder names matter: the muq
package picks the loader by the substrings "muq" and "xlm-roberta" of the
model name (muq_mulan/models/audio.py and text.py).
"""

import os

REPOS = {
    # MuQ, the self-supervised music model. Weights CC BY-NC 4.0.
    "muq": {
        "id": "OpenMuQ/MuQ-large-msd-iter",
        "revision": "0562a57814f6f8bbd9fdea0a25921a2fce1a841a",
        "dir": "muq-large-msd-iter",
        "files": ["config.json", "model.safetensors"],
        "sha256": {"model.safetensors": "273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6"},
    },
    # MuQ-MuLan, the joint music-text model. Weights CC BY-NC 4.0.
    "mulan": {
        "id": "OpenMuQ/MuQ-MuLan-large",
        "revision": "2e01c796b71dca71b45251384c04cd7b237c9020",
        "dir": "muq-mulan-large",
        "files": ["config.json", "pytorch_model.bin"],
        "sha256": {"pytorch_model.bin": "d42ae3f7cb9b66759ee0089ddc70e2f28b130c2d8ba621457358272d32dd0444"},
    },
    # text tower base of MuQ-MuLan (its weights are replaced by the
    # MuQ-MuLan checkpoint, config and tokenizer are used). MIT.
    "text": {
        "id": "FacebookAI/xlm-roberta-base",
        "revision": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
        "dir": "xlm-roberta-base",
        "files": ["config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json"],
        "sha256": {"model.safetensors": "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb"},
    },
}


def models_dir() -> str:
    """Folder of the weights."""
    return os.getenv("MUQ_MODELS_DIR", "/models/muq")


def path(root: str, name: str) -> str:
    """Folder of one repository."""
    return os.path.join(root, REPOS[name]["dir"])


def missing(root: str, names=None) -> list:
    """Files of the pinned snapshots that are not on disk."""
    lost = []
    for name in names or REPOS:
        for f in REPOS[name]["files"]:
            p = os.path.join(path(root, name), f)
            if not os.path.isfile(p) or os.path.getsize(p) == 0:
                lost.append(p)

    return lost


def corrupt(root: str) -> list:
    """Weight files whose sha256 is not the pinned one (reads every file: slow)."""
    import hashlib

    bad = []
    for name, repo in REPOS.items():
        for f, want in repo["sha256"].items():
            p = os.path.join(path(root, name), f)
            if not os.path.isfile(p):
                continue

            h = hashlib.sha256()
            with open(p, "rb") as src:
                while chunk := src.read(8 << 20):
                    h.update(chunk)

            if h.hexdigest() != want:
                bad.append(p)

    return bad

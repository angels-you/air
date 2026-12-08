"""Fetches the pinned weights into SONGFORMER_MODELS_DIR. Run once (an init
job or the image build); the server itself never downloads anything.

    python -m app.download            # the four repositories, 2.8 GB
    python -m app.download --check    # only verify the files and their sha256
"""

import argparse
import os
import sys

from .weights import REPOS, corrupt, models_dir, missing


def main() -> int:
    """Download the pinned snapshots as plain folders."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify only, no network")
    args = ap.parse_args()

    root = models_dir()
    if not args.check:
        from huggingface_hub import snapshot_download

        for name, repo in REPOS.items():
            target = os.path.join(root, repo["dir"])
            print(f"{name}: {repo['id']}@{repo['revision']} -> {target}", flush=True)
            snapshot_download(repo_id=repo["id"], revision=repo["revision"], local_dir=target, allow_patterns=repo["files"])

    lost = missing(root)
    if lost:
        print("missing: " + ", ".join(lost), file=sys.stderr)
        return 1

    bad = corrupt(root)
    if bad:
        print("sha256 mismatch: " + ", ".join(bad), file=sys.stderr)
        return 1

    print("weights complete and verified in " + root)
    return 0


if __name__ == "__main__":
    sys.exit(main())

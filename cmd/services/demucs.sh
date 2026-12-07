#!/usr/bin/env bash
# demucs.sh: builds services/demucs and pushes angelsyou/air-demucs to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/demucs.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one demucs "${1:-}"

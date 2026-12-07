#!/usr/bin/env bash
# librosa.sh: builds services/librosa and pushes angelsyou/air-librosa to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/librosa.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one librosa "${1:-}"

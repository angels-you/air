#!/usr/bin/env bash
# whisper.sh: builds services/whisper and pushes angelsyou/air-whisper to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/whisper.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one whisper "${1:-}"

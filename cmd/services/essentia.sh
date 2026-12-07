#!/usr/bin/env bash
# essentia.sh: builds services/essentia and pushes angelsyou/air-essentia to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/essentia.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one essentia "${1:-}"

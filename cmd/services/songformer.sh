#!/usr/bin/env bash
# songformer.sh: builds services/songformer and pushes angelsyou/air-songformer
# to Docker Hub as <version> and latest (docker login first).
#   cmd/services/songformer.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one songformer "${1:-}"

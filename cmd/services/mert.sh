#!/usr/bin/env bash
# mert.sh: builds services/mert and pushes angelsyou/air-mert to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/mert.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one mert "${1:-}"

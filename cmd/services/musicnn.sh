#!/usr/bin/env bash
# musicnn.sh: builds services/musicnn and pushes angelsyou/air-musicnn to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/musicnn.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one musicnn "${1:-}"

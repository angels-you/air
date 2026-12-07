#!/usr/bin/env bash
# panns.sh: builds services/panns and pushes angelsyou/air-panns to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/panns.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one panns "${1:-}"

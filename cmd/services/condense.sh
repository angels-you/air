#!/usr/bin/env bash
# condense.sh: builds services/condense and pushes angelsyou/air-condense to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/condense.sh <version>
#   NO_LATEST=1, PUSH_TRIES=3: see cmd/services/index.sh (CPU only: no GPU build)
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one condense "${1:-}"

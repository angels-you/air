#!/usr/bin/env bash
# basicpitch.sh: builds services/basicpitch and pushes angelsyou/air-basicpitch to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/basicpitch.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one basicpitch "${1:-}"

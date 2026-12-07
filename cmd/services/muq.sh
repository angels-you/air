#!/usr/bin/env bash
# muq.sh: builds services/muq and pushes angelsyou/air-muq to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/muq.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one muq "${1:-}"

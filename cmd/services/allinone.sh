#!/usr/bin/env bash
# allinone.sh: builds services/allinone and pushes angelsyou/air-allinone to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/allinone.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one allinone "${1:-}"

#!/usr/bin/env bash
# clap.sh: builds services/clap and pushes angelsyou/air-clap to Docker Hub
# as <version> and latest (docker login first).
#   cmd/services/clap.sh <version>
#   NO_LATEST=1, GPU=1, PUSH_TRIES=3: see cmd/services/index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

push_one clap "${1:-}"

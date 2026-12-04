#!/usr/bin/env bash
# build.sh: tests, then builds the air image for the local platform and
# loads it into docker.
#   cmd/build.sh [version]        default: the git tag or short commit, else dev
#   SKIP_TESTS=1 cmd/build.sh     without the tests
#   IMAGE=me/air cmd/build.sh     another image name
set -euo pipefail
cd "$(dirname "$0")/.."
. cmd/lib.sh

IMAGE=${IMAGE:-angelsyou/air}
VERSION=$(version "${1:-${TAG:-}}")

need_docker

if [ -z "${SKIP_TESTS:-}" ]; then
  go vet ./...
  go test ./...
fi

# shellcheck disable=SC2046
docker build -f cmd/Dockerfile \
  $(labels "$VERSION") \
  -t "$IMAGE:$VERSION" -t "$IMAGE:latest" .

echo "built $IMAGE:$VERSION and $IMAGE:latest"

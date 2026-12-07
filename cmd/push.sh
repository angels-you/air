#!/usr/bin/env bash
# push.sh: tests, then builds air for linux/amd64 and linux/arm64 and pushes
# the version tag and latest to Docker Hub. Run docker login once before.
#   cmd/push.sh <version>              e.g. cmd/push.sh 1.0.0; without it:
#                                      the git tag or short commit
#   NO_LATEST=1 cmd/push.sh 1.1.0-rc1  without moving latest
#   IMAGE=me/air cmd/push.sh 1.0.0     another image name
#   SKIP_TESTS=1 cmd/push.sh 1.0.0     without the tests
# The image holds the binary, ffmpeg, ffprobe, fpcalc, config/, prompts/ and
# schemas/ only: no .env, no keys (.dockerignore keeps every hidden file out
# of the build). The model images: cmd/services/index.sh <version>.
set -euo pipefail
cd "$(dirname "$0")/.."
. cmd/lib.sh

IMAGE=${IMAGE:-angelsyou/air}
VERSION=$(version "${1:-${TAG:-}}")

if [ "$VERSION" = dev ]; then
  echo "usage: cmd/push.sh <version>   (no git commit to name the version after)"
  exit 1
fi

need_push

# a release is a tested tree
if [ -z "${SKIP_TESTS:-}" ]; then
  go vet ./...
  go test ./...
fi

# shellcheck disable=SC2046
docker buildx build -f cmd/Dockerfile \
  --builder "$BUILDER" \
  --platform "$PLATFORMS" \
  $(labels "$VERSION") \
  $(tags "$IMAGE" "$VERSION") \
  --push .

echo "pushed $IMAGE:$VERSION ($PLATFORMS)"

#!/usr/bin/env bash
# lib.sh: shared by build.sh, push.sh and services.sh (sourced, not run).

BUILDER=${BUILDER:-air}
PLATFORMS=${PLATFORMS:-linux/amd64,linux/arm64}
SOURCE=https://github.com/angels-you/air

# version: the argument, else the git tag of HEAD, else the short commit, else dev
version() {
  if [ -n "${1:-}" ]; then
    echo "${1#v}"
    return
  fi
  local v
  v=$(git describe --tags --exact-match 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo dev)
  echo "${v#v}"
}

# revision: the full commit, empty outside git
revision() {
  git rev-parse HEAD 2>/dev/null || true
}

# labels: the OCI build arguments of cmd/Dockerfile
labels() {
  echo --build-arg "VERSION=$1" \
    --build-arg "REVISION=$(revision)" \
    --build-arg "CREATED=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

# oci: the same as --label flags, for the Dockerfiles of services/
oci() {
  echo --label "org.opencontainers.image.version=$1" \
    --label "org.opencontainers.image.revision=$(revision)" \
    --label "org.opencontainers.image.created=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --label "org.opencontainers.image.source=$SOURCE" \
    --label "org.opencontainers.image.url=https://angels.you"
}

# need_docker: docker runs
need_docker() {
  command -v docker >/dev/null 2>&1 || { echo "docker is not installed"; exit 1; }
  docker info >/dev/null 2>&1 || { echo "docker is not running: start Docker and try again"; exit 1; }
}

# need_push: buildx, a multi-platform builder and a Docker Hub login
need_push() {
  need_docker

  docker buildx version >/dev/null 2>&1 || { echo "docker buildx is missing: install the buildx plugin (it ships with Docker Desktop)"; exit 1; }

  # SKIP_LOGIN_CHECK=1 for another registry or a credential setup this check does not know
  if [ -z "${SKIP_LOGIN_CHECK:-}" ]; then
    local cfg="${DOCKER_CONFIG:-$HOME/.docker}/config.json"
    if ! grep -q 'index.docker.io' "$cfg" 2>/dev/null; then
      echo "not logged in to Docker Hub: run 'docker login' first (SKIP_LOGIN_CHECK=1 skips this check)"
      exit 1
    fi
  fi

  # the default docker driver builds one platform only: a docker-container
  # builder is made once and reused
  if ! docker buildx inspect "$BUILDER" >/dev/null 2>&1; then
    docker buildx create --name "$BUILDER" --driver docker-container >/dev/null
  fi
}

# tags: -t image:version, and -t image:latest unless NO_LATEST is set
# (a third argument is the tag suffix: -gpu)
tags() {
  echo -t "${1}:${2}${3:-}"
  if [ -z "${NO_LATEST:-}" ] && [ "$2" != latest ]; then
    echo -t "${1}:latest${3:-}"
  fi
}

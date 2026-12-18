#!/usr/bin/env bash
# run.sh: runs air locally in docker with cmd/.env.common (shared keys:
# OpenAI), cmd/.env.providers (every provider) and cmd/.env (the run; it
# wins on a duplicate key). The first time: cp cmd/.env.example cmd/.env
# (every key in one file; the other two are optional, none is in git).
# Without NATS_URL in the
# environment a local nats with JetStream is started in the docker network
# air-dev (container air-nats, port NATS_PORT=4223 on the host) and used.
# The config/ folder of the repository is mounted: edits of profiles.json
# and pricing.json apply on the next start without a rebuild. With
# MODELS=1 the local model services (cmd/services.sh: librosa, CLAP,
# Demucs, Whisper ...) are started in the same network.
#   cmd/run.sh [version]           default: latest (cmd/build.sh first)
#   MODELS=1 cmd/run.sh            with every enabled local model service
#   MODELS="librosa clap" cmd/run.sh   with some of them
#   GPU=1 MODELS=1 cmd/run.sh      the GPU images of the models (NVIDIA host, see cmd/services.sh)
#   RUNPOD=1 cmd/run.sh           FFmpeg + remote CLAP, key from cmd/runpod/.env
#   RUNPOD=bundle RUNPOD_BUNDLE_ENDPOINT=ID cmd/run.sh    isolated four-model test
#   APP_ENV=stage cmd/run.sh       another environment than the env file
#   cmd/run.sh stop                stops air, the model services and the local nats
# With PORT set in the env file the check page is published on that port,
# with GRPC_PORT the gRPC server.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE=${IMAGE:-angelsyou/air}
NETWORK=air-dev
# the settings in three files: the run, the shared keys (OpenAI ...), the providers
ENV_FILE=${ENV_FILE:-cmd/.env}
ENV_COMMON=${ENV_COMMON:-cmd/.env.common}
ENV_PROVIDERS=${ENV_PROVIDERS:-cmd/.env.providers}

# docker --env-file takes values literally: KEY='x' would pass the quotes and
# KEY=x #note the comment. normalize writes a private copy without them.
normalize() {
  awk '
    /^[[:space:]]*(#|$)/ { next }
    {
      eq = index($0, "="); if (!eq) next
      key = substr($0, 1, eq - 1); val = substr($0, eq + 1)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", key)
      q = substr(val, 1, 1)
      if (q == "\"" || q == "\047") {
        rest = substr(val, 2); end = index(rest, q)
        val = end ? substr(rest, 1, end - 1) : rest
      } else {
        sub(/[[:space:]]+#.*$/, "", val)
        gsub(/[[:space:]]+$/, "", val)
      }
      print key "=" val
    }' "$1"
}

ENV_TMP=$(mktemp -d)
chmod 700 "$ENV_TMP"
trap 'rm -rf "$ENV_TMP"' EXIT

touch "$ENV_TMP/settings"
chmod 600 "$ENV_TMP/settings"
ENV_FILES=(--env-file "$ENV_TMP/settings")
for f in "$ENV_COMMON" "$ENV_PROVIDERS" "$ENV_FILE"; do
  if [ -f "$f" ]; then
    normalize "$f" >> "$ENV_TMP/settings"
  else
    echo "run: $f not found, skipped" >&2
  fi
done
[ -f "$ENV_FILE" ] || echo "run: no $ENV_FILE: cp cmd/.env.example $ENV_FILE and set the keys (the defaults are used)" >&2

# stop
if [ "${1:-}" = "stop" ]; then
  docker rm -f air air-nats >/dev/null 2>&1 || true
  cmd/services.sh stop >/dev/null
  echo "stopped"
  exit 0
fi

VERSION=${1:-latest}

# Use only the endpoint key from the bench file. Never pass its value in argv.
CLAP_TARGET=$(awk -F= '$1=="CLAP_DEVICE" {v=tolower($2)} END {print v}' "$ENV_TMP/settings" 2>/dev/null || true)
if [ "${RUNPOD:-}" = "1" ] || [ "${RUNPOD:-}" = "bundle" ]; then
  CLAP_TARGET=runpod
  if [ -n "${RUNPOD_API:-}" ]; then
    ENV_FILES+=(-e RUNPOD_API)
  elif [ -f cmd/runpod/.env ]; then
    normalize cmd/runpod/.env | awk '/^RUNPOD_API=/{print}' >> "$ENV_TMP/settings"
  fi
  if [ -z "${RUNPOD_API:-}" ] && ! grep -q '^RUNPOD_API=.' "$ENV_TMP/settings"; then
    echo "run: set RUNPOD_API in cmd/runpod/.env or the environment" >&2
    exit 1
  fi
  if [ "$RUNPOD" = bundle ]; then
    : "${RUNPOD_BUNDLE_ENDPOINT:?set RUNPOD_BUNDLE_ENDPOINT to the four-model test endpoint ID}"
    ENV_FILES+=(-e RUNPOD_ENABLED=true -e RUNPOD_BUNDLE_ENDPOINT="$RUNPOD_BUNDLE_ENDPOINT"
      -e RUNPOD_BUNDLE_WAIT="${RUNPOD_BUNDLE_WAIT:-2s}" -e RUNPOD_TIMEOUT="${RUNPOD_TIMEOUT:-480s}"
      -e REPORT_DEFAULT_PROFILE=runpod_bundle -e CLAP_ENABLED=false)
  else
    ENV_FILES+=(-e RUNPOD_ENABLED=true -e RUNPOD_ENDPOINT="${RUNPOD_ENDPOINT:-b0giash6vehnyg}"
      -e CLAP_ENABLED=true -e CLAP_DEVICE=runpod -e REPORT_DEFAULT_PROFILE="${REPORT_DEFAULT_PROFILE:-runpod}")
  fi
  if [ "$RUNPOD" = bundle ] || [ "${REPORT_DEFAULT_PROFILE:-runpod}" = runpod ]; then
    ENV_FILES+=(-e REPORT_MAX_COST="${REPORT_MAX_COST:-0.01}" -e REPORT_STRICT_BUDGET=true)
  fi
fi

# the network, the shared temp volume and the local nats
docker network inspect "$NETWORK" >/dev/null 2>&1 || docker network create "$NETWORK" >/dev/null
docker volume inspect air-tmp >/dev/null 2>&1 || docker volume create air-tmp >/dev/null

NATS_ARGS=()
if [ -z "${NATS_URL:-}" ]; then
  if ! docker ps --format '{{.Names}}' | grep -qx air-nats; then
    docker rm -f air-nats >/dev/null 2>&1 || true
    docker run -d --name air-nats --network "$NETWORK" -p "127.0.0.1:${NATS_PORT:-4223}:4222" nats:2-alpine -js >/dev/null
    echo "nats: nats://localhost:${NATS_PORT:-4223} (container air-nats)"
  fi
  NATS_ARGS=(-e NATS_URL=nats://air-nats:4222)
else
  NATS_ARGS=(-e NATS_URL="$NATS_URL")
fi

# the local model services: one container per model (cmd/services.sh)
if [ -n "${MODELS:-}" ]; then
  # MODELS=1: those with <NAME>_ENABLED=true in the env files (the last
  # file wins); MODELS="librosa clap whisper": exactly these
  if [ "$MODELS" = "1" ]; then
    MODELS=""
    for n in librosa clap demucs whisper essentia allinone musicnn mert muq panns basicpitch songformer condense; do
      key="$(echo "$n" | tr '[:lower:]' '[:upper:]')_ENABLED"
      v=$(awk -F= -v name="$key" '$1==name {v=$2} END {print v}' "$ENV_TMP/settings")
      [ "$v" = "true" ] && MODELS="$MODELS $n"
    done
    echo "run: model services:${MODELS:- none enabled}"
  fi
  services=()
  for n in $MODELS; do
    if [ "$n" = clap ] && [ "$CLAP_TARGET" = runpod ]; then continue; fi
    services+=("$n")
  done
  if [ "${#services[@]}" -gt 0 ]; then cmd/services.sh up "${services[@]}"; fi
fi

# the environment: APP_ENV of the shell wins over the env file (dev, stage, prod)
ENV_ARGS=()
if [ -n "${APP_ENV:-}" ]; then
  ENV_ARGS=(-e APP_ENV="$APP_ENV")
fi

# GPU=1: the GPU services are started by cmd/services.sh; air is told
# their device so that they queue under GPU_CONCURRENCY
if [ -n "${GPU:-}" ]; then
  for n in CLAP DEMUCS WHISPER ALLINONE MERT MUQ PANNS SONGFORMER; do
    if [ "$n" = CLAP ] && [ "$CLAP_TARGET" = runpod ]; then continue; fi
    ENV_ARGS+=(-e "${n}_DEVICE=cuda")
  done
fi

# Keep local entry points that can start a paid GPU on loopback.
BIND=""
if [ "$CLAP_TARGET" = runpod ]; then BIND="127.0.0.1:"; fi

# the check page: PORT of the env file, published on the same host port
PAGE_PORT=$(awk -F= '$1=="PORT" {v=$2} END {print v}' "$ENV_TMP/settings")
PAGE_ARGS=()
if [ -n "$PAGE_PORT" ]; then
  PAGE_ARGS=(-p "${BIND}$PAGE_PORT:$PAGE_PORT")
  echo "page: http://localhost:$PAGE_PORT"
fi

# gRPC: GRPC_PORT of the env file, published on the same host port
RPC_PORT=$(awk -F= '$1=="GRPC_PORT" {v=$2} END {print v}' "$ENV_TMP/settings")
if [ -n "${GRPC_PORT:-}" ]; then
  RPC_PORT=$GRPC_PORT
  ENV_ARGS+=(-e GRPC_PORT="$RPC_PORT")
fi
if [ -n "${GRPC_TOKEN:-}" ]; then ENV_ARGS+=(-e GRPC_TOKEN); fi
RPC_ARGS=()
if [ -n "$RPC_PORT" ]; then
  RPC_ARGS=(-p "${BIND}$RPC_PORT:$RPC_PORT")
  echo "grpc: localhost:$RPC_PORT"
fi

# air in the foreground: Ctrl+C stops it gracefully
docker rm -f air >/dev/null 2>&1 || true
docker run --rm --name air \
  --network "$NETWORK" \
  ${ENV_FILES[@]+"${ENV_FILES[@]}"} \
  ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} \
  "${NATS_ARGS[@]}" \
  -v air-tmp:/tmp/reporter \
  -v "$PWD/config:/etc/reporter/config:ro" \
  --stop-timeout 75 \
  -p 8080:8080 \
  ${PAGE_ARGS[@]+"${PAGE_ARGS[@]}"} \
  ${RPC_ARGS[@]+"${RPC_ARGS[@]}"} \
  "$IMAGE:$VERSION"

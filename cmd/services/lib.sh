#!/usr/bin/env bash
# lib.sh: shared by cmd/services.sh and the scripts of this folder (sourced
# from the repository root, not run): the names of the model services,
# their platforms and GPU builds, and the push of one image.
. cmd/lib.sh

ALL=(librosa clap demucs whisper essentia allinone musicnn mert muq panns basicpitch songformer condense)

# essentia has wheels for linux/amd64 only
platform() { case "$1" in essentia) echo linux/amd64 ;; *) echo "" ;; esac; }

# GPU mode (GPU=1): which services have a GPU build and its build args
gpu()  { [ -n "${GPU:-}" ] && case "$1" in clap|demucs|whisper|allinone|mert|muq|panns|songformer) return 0 ;; esac; return 1; }
buildargs() {
  gpu "$1" || return 0
  case "$1" in
    whisper) echo "-f services/whisper/Dockerfile.gpu --build-arg WHISPER_MODEL=${WHISPER_GPU_MODEL:-large-v3-turbo}" ;;
    muq|songformer) echo "--build-arg TORCH_VERSION=2.7.1 --build-arg TORCHVISION_VERSION=0.22.1 --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128" ;;
    *)       echo "--build-arg TORCH_VERSION=2.7.1 --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128" ;;
  esac
}

# name -> container port, memory limit
port()   { case "$1" in librosa) echo 8091 ;; allinone|muq|musicnn) echo 8090 ;; *) echo 8080 ;; esac; }
memory() { case "$1" in librosa) echo 2g ;; clap) echo 6g ;; demucs) echo 4g ;; whisper) echo 4g ;; essentia) echo 4g ;;
                        allinone) echo 8g ;; musicnn) echo 3g ;; mert) echo 4g ;; muq) echo 8g ;; panns) echo 4g ;; basicpitch) echo 3g ;; songformer) echo 8g ;; condense) echo 2g ;; esac; }

# extra docker run flags of one service: volumes, scratch space, settings
# (panns: the settings of its .env.example)
extra() {
  case "$1" in
    demucs)     echo "-v air-demucs-work:/work -e DEMUCS_WORK_DIR=/work --tmpfs /tmp:size=64m,mode=1777" ;;
    allinone)   echo "--tmpfs /tmp:size=256m --tmpfs /work:size=2g,uid=10001,gid=10001,mode=0700 -e ALLINONE_MAX_SECONDS=${ALLINONE_MAX_SECONDS:-600}" ;;
    essentia)   echo "-v air-essentia-models:/models:ro -e ESSENTIA_MODELS_DIR=/models/essentia --tmpfs /tmp:size=1536m,mode=1777 --pids-limit 256" ;;
    muq)        echo "-v air-muq-models:/models/muq:ro --tmpfs /tmp:size=1g,mode=1777" ;;
    songformer) echo "-v air-songformer-models:/models/songformer:ro --tmpfs /tmp:size=1g,mode=1777" ;;
    basicpitch) echo "-e ORT_DISABLE_TELEMETRY=1 --tmpfs /tmp:size=1g,mode=1777" ;;
    whisper)    echo "-e ORT_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_TELEMETRY=1 --tmpfs /tmp:size=1g" ;;
    panns)      echo "$(grep -E '^[A-Z_]+=.' services/panns/.env.example | sed 's/^/-e /' | tr '\n' ' ')--tmpfs /tmp:size=512m,mode=1777" ;;
    *)          echo "--tmpfs /tmp:size=1g,mode=1777" ;;
  esac
}

# known: the name is a service
known() { local a; for a in "${ALL[@]}"; do [ "$a" = "$1" ] && return 0; done; return 1; }

# image: the pushed reference of a service and a version (-gpu in GPU mode)
image() { if gpu "$1"; then echo "angelsyou/air-$1:$2-gpu"; else echo "angelsyou/air-$1:$2"; fi; }

# pushed: the image of the service and the version is on Docker Hub
pushed() { docker buildx imagetools inspect "$(image "$1" "$2")" >/dev/null 2>&1; }

# push_one: builds one service for its platforms and pushes the version
# and latest (NO_LATEST=1: only the version) to Docker Hub
push_one() {
  local n=$1 v=${2:-} p s="" try=1
  v=${v#v}
  if [ -z "$v" ] || [ "$v" = dev ]; then
    echo "usage: cmd/services/$n.sh <version>   (dev is the local tag)"
    exit 1
  fi
  need_push
  p=$(platform "$n")
  if gpu "$n"; then p=linux/amd64; s=-gpu; fi
  # the weights come from the network during the build: a failed try
  # (dns, a dropped download) is repeated, the finished layers are cached
  # shellcheck disable=SC2046
  until docker buildx build --builder "$BUILDER" --platform "${p:-$PLATFORMS}" $(buildargs "$n") $(oci "$v") \
    $(tags "angelsyou/air-$n" "$v" "$s") --push "services/$n"; do
    if [ "$try" -ge "${PUSH_TRIES:-3}" ]; then
      echo "push: angelsyou/air-$n failed after $try tries"
      exit 1
    fi
    try=$((try + 1))
    echo "push: angelsyou/air-$n failed, try $try of ${PUSH_TRIES:-3} in 15s"
    sleep 15
  done
  echo "pushed angelsyou/air-$n:$v$s (${p:-$PLATFORMS})"
}

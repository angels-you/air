#!/usr/bin/env bash
# services.sh: the local model services of services/ (one container per
# model) in the docker network air-dev, named air-<name> so the default
# <NAME>_URL of air reaches them. Containers are read-only, non-root,
# without capabilities; weights are inside the images, except essentia
# and muq (volumes air-essentia-models and air-muq-models, see weights).
#   cmd/services.sh build [name...]      build the images (default: all), one at a time
#   cmd/services.sh weights              download the essentia and muq weights into their volumes
#   cmd/services.sh up [name...]         start (default: all)
#   cmd/services.sh stop [name...]       stop and remove
#   cmd/services.sh status               state and health of every service
#   cmd/services.sh push <version> [name...]   linux/amd64 and linux/arm64 (essentia: amd64) to
#                                        Docker Hub as <version> and latest (docker login first);
#                                        NO_LATEST=1 keeps latest where it is
# GPU=1 is the GPU mode (NVIDIA, linux/amd64): clap, demucs, whisper,
# allinone, mert, muq and panns are built with CUDA 12.8 (torch 2.7.1+cu128,
# whisper on the CUDA 12.8 + cuDNN 9 base), tagged <version>-gpu and started
# with --gpus all and <NAME>_DEVICE=cuda; librosa, essentia, musicnn and
# basicpitch are the same CPU images in both modes. The host needs the NVIDIA
# driver (570 or newer for the Blackwell cards) and nvidia-container-toolkit:
#   GPU=1 cmd/services.sh build && GPU=1 cmd/services.sh up
#   cmd/services.sh gpu                  what the GPU and each service report
# The images redistribute third party model weights: check their licences
# before pushing to a public repository (LICENSES.md).
# VERSION=dev by default. PUBLISH=1 also publishes each service on
# 127.0.0.1:181xx for the cmd tools of services/<name>/cmd.
# All eleven together need about 9 GB idle and up to 16 GB while working:
# on a small machine start a subset (cmd/services.sh up librosa clap whisper).
set -euo pipefail
cd "$(dirname "$0")/.."
. cmd/lib.sh

NETWORK=air-dev
VERSION=${VERSION:-dev}
ALL=(librosa clap demucs whisper essentia allinone musicnn mert muq panns basicpitch)

# name -> container port, memory limit, host port with PUBLISH=1
port()   { case "$1" in librosa) echo 8091 ;; allinone|muq|musicnn) echo 8090 ;; *) echo 8080 ;; esac; }
memory() { case "$1" in librosa) echo 2g ;; clap) echo 6g ;; demucs) echo 4g ;; whisper) echo 4g ;; essentia) echo 4g ;;
                        allinone) echo 8g ;; musicnn) echo 3g ;; mert) echo 4g ;; muq) echo 8g ;; panns) echo 4g ;; basicpitch) echo 3g ;; esac; }
host()   { case "$1" in librosa) echo 18101 ;; clap) echo 18102 ;; demucs) echo 18103 ;; whisper) echo 18104 ;; essentia) echo 18105 ;;
                        allinone) echo 18106 ;; musicnn) echo 18107 ;; mert) echo 18108 ;; muq) echo 18109 ;; panns) echo 18110 ;; basicpitch) echo 18111 ;; esac; }
# essentia has wheels for linux/amd64 only
platform() { case "$1" in essentia) echo linux/amd64 ;; *) echo "" ;; esac; }

# extra docker run flags of one service: volumes, scratch space, settings
extra() {
  case "$1" in
    demucs)     echo "-v air-demucs-work:/work -e DEMUCS_WORK_DIR=/work --tmpfs /tmp:size=64m,mode=1777" ;;
    allinone)   echo "--tmpfs /tmp:size=256m --tmpfs /work:size=2g,uid=10001,gid=10001,mode=0700 -e ALLINONE_MAX_SECONDS=${ALLINONE_MAX_SECONDS:-600}" ;;
    essentia)   echo "-v air-essentia-models:/models:ro -e ESSENTIA_MODELS_DIR=/models/essentia --tmpfs /tmp:size=1536m,mode=1777 --pids-limit 256" ;;
    muq)        echo "-v air-muq-models:/models/muq:ro --tmpfs /tmp:size=1g,mode=1777" ;;
    basicpitch) echo "-e ORT_DISABLE_TELEMETRY=1 --tmpfs /tmp:size=1g,mode=1777" ;;
    whisper)    echo "-e ORT_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_TELEMETRY=1 --tmpfs /tmp:size=1g" ;;
    panns)      echo "--env-file services/panns/.env.example --tmpfs /tmp:size=512m,mode=1777" ;;
    *)          echo "--tmpfs /tmp:size=1g,mode=1777" ;;
  esac
}

# GPU mode: which services have a GPU build, its tag, build args and run flags
gpu()  { [ -n "${GPU:-}" ] && case "$1" in clap|demucs|whisper|allinone|mert|muq|panns) return 0 ;; esac; return 1; }
tag()  { if gpu "$1"; then echo "$VERSION-gpu"; else echo "$VERSION"; fi; }
buildargs() {
  gpu "$1" || return 0
  case "$1" in
    whisper) echo "-f services/whisper/Dockerfile.gpu --build-arg WHISPER_MODEL=${WHISPER_GPU_MODEL:-large-v3-turbo}" ;;
    muq)     echo "--build-arg TORCH_VERSION=2.7.1 --build-arg TORCHVISION_VERSION=0.22.1 --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128" ;;
    *)       echo "--build-arg TORCH_VERSION=2.7.1 --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128" ;;
  esac
}
gpuflags() {
  gpu "$1" || return 0
  d="$(echo "$1" | tr '[:lower:]' '[:upper:]')_DEVICE=cuda"
  case "$1" in
    whisper) echo "--gpus all -e $d -e WHISPER_COMPUTE_TYPE=${WHISPER_GPU_COMPUTE_TYPE:-float16}" ;;
    *)       echo "--gpus all -e $d -e CUDA_CACHE_PATH=/tmp/nv" ;;
  esac
}

names() { if [ "$#" -gt 0 ]; then echo "$@"; else echo "${ALL[@]}"; fi; }

ACTION=${1:?usage: cmd/services.sh build|weights|up|stop|status|gpu|push [name...]}
shift

case "$ACTION" in
  build)
    need_docker
    for n in $(names "$@"); do
      p=$(platform "$n")
      gpu "$n" && p=linux/amd64
      # shellcheck disable=SC2046
      docker build ${p:+--platform "$p"} $(buildargs "$n") $(oci "$VERSION") -t "angelsyou/air-$n:$(tag "$n")" "services/$n"
      echo "built angelsyou/air-$n:$(tag "$n")"
    done
    ;;

  weights)
    docker run --rm --platform linux/amd64 -v air-essentia-models:/models -e ESSENTIA_MODELS_DIR=/models/essentia \
      --entrypoint python "angelsyou/air-essentia:$VERSION" download.py
    docker run --rm -v air-muq-models:/models/muq -e HF_HUB_OFFLINE=0 "angelsyou/air-muq:$VERSION" python -m app.download
    ;;

  up)
    docker network inspect "$NETWORK" >/dev/null 2>&1 || docker network create "$NETWORK" >/dev/null
    for n in $(names "$@"); do
      p=$(platform "$n")
      PUB=()
      [ -n "${PUBLISH:-}" ] && PUB=(-p "127.0.0.1:$(host "$n"):$(port "$n")")
      docker rm -f "air-$n" >/dev/null 2>&1 || true
      # shellcheck disable=SC2046
      docker run -d --name "air-$n" --network "$NETWORK" ${p:+--platform "$p"} \
        --read-only --cap-drop ALL --security-opt no-new-privileges:true --init \
        --memory "$(memory "$n")" --restart unless-stopped \
        ${PUB[@]+"${PUB[@]}"} $(extra "$n") $(gpuflags "$n") \
        "angelsyou/air-$n:$(tag "$n")" >/dev/null
      echo "air-$n: http://air-$n:$(port "$n")${PUBLISH:+ (http://127.0.0.1:$(host "$n"))}$(gpu "$n" && echo " [gpu]" || true)"
    done
    ;;

  stop)
    for n in $(names "$@"); do
      docker rm -f "air-$n" >/dev/null 2>&1 || true
    done
    echo "stopped"
    ;;

  status)
    for n in "${ALL[@]}"; do
      state=$(docker inspect -f '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}' "air-$n" 2>/dev/null) || state=absent
      echo "air-$n: $state"
    done
    ;;

  gpu)
    # the card as docker sees it, then the device every running service reports
    docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
    for n in "${ALL[@]}"; do
      docker inspect "air-$n" >/dev/null 2>&1 || continue
      path=/readyz; [ "$n" = clap ] && path=/healthz
      echo "air-$n: $(docker exec "air-$n" python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$(port "$n")$path', timeout=5).read().decode()[:300])" 2>&1 | tail -1)"
    done
    ;;

  push)
    V=${1:?usage: cmd/services.sh push <version> [name...]}
    shift
    V=${V#v}
    if [ "$V" = dev ]; then
      echo "usage: cmd/services.sh push <version> [name...]   (dev is the local tag)"
      exit 1
    fi
    for n in $(names "$@"); do
      [ -d "services/$n" ] || { echo "push: no service $n (${ALL[*]})"; exit 1; }
    done
    need_push
    for n in $(names "$@"); do
      p=$(platform "$n")
      s=""
      if gpu "$n"; then p=linux/amd64; s=-gpu; fi
      # shellcheck disable=SC2046
      docker buildx build --builder "$BUILDER" --platform "${p:-$PLATFORMS}" $(buildargs "$n") $(oci "$V") \
        $(tags "angelsyou/air-$n" "$V" "$s") --push "services/$n"
      echo "pushed angelsyou/air-$n:$V$s (${p:-$PLATFORMS})"
    done
    ;;

  *)
    echo "usage: cmd/services.sh build|weights|up|stop|status|gpu|push [name...]"
    exit 1
    ;;
esac

#!/usr/bin/env bash
# services.sh: the local model services of services/ (one container per
# model) in the docker network air-dev, named air-<name> so the default
# <NAME>_URL of air reaches them. Containers are read-only, non-root,
# without capabilities; weights are inside the images, except essentia,
# muq and songformer (volumes air-<name>-models, see weights).
#   cmd/services.sh build [name...]      build the images (default: all), one at a time
#   cmd/services.sh weights              download the essentia, muq and songformer weights into their volumes
#   cmd/services.sh up [name...]         start (default: all)
#   cmd/services.sh stop [name...]       stop and remove
#   cmd/services.sh status               state and health of every service
#   cmd/services.sh push <version> [name...]   the same as cmd/services/index.sh: every image to
#                                        Docker Hub with the progress (cmd/services/<name>.sh: one)
# GPU=1 is the GPU mode (NVIDIA, linux/amd64): clap, demucs, whisper,
# allinone, mert, muq, panns and songformer are built with CUDA 12.8 (torch 2.7.1+cu128,
# whisper on the CUDA 12.8 + cuDNN 9 base), tagged <version>-gpu and started
# with --gpus all and <NAME>_DEVICE=cuda; librosa, essentia, musicnn,
# basicpitch and condense are the same CPU images in both modes. The host needs the NVIDIA
# driver (570 or newer for the Blackwell cards) and nvidia-container-toolkit:
#   GPU=1 cmd/services.sh build && GPU=1 cmd/services.sh up
#   cmd/services.sh gpu                  what the GPU and each service report
# The images redistribute third party model weights: check their licences
# before pushing to a public repository (LICENSES.md).
# VERSION=dev by default. PUBLISH=1 also publishes each service on
# 127.0.0.1:20000 ... 20012 for the cmd tools of services/<name>/cmd.
# The twelve before condense together need about 12 GB idle and up to 21 GB
# while working (condense has no weights and a 2 GB limit): on a small
# machine start a subset (cmd/services.sh up librosa clap whisper).
set -euo pipefail
cd "$(dirname "$0")/.."
# the names, platforms, GPU builds and the push of the services
. cmd/services/lib.sh

NETWORK=air-dev
VERSION=${VERSION:-dev}

# name -> host port with PUBLISH=1
host()   { case "$1" in librosa) echo 20000 ;; clap) echo 20001 ;; demucs) echo 20002 ;; whisper) echo 20003 ;; essentia) echo 20004 ;;
                        allinone) echo 20005 ;; musicnn) echo 20006 ;; mert) echo 20007 ;; muq) echo 20008 ;; panns) echo 20009 ;; basicpitch) echo 20010 ;; songformer) echo 20011 ;; condense) echo 20012 ;; esac; }


# GPU mode: which services have a GPU build, its tag, build args and run flags
tag()  { if gpu "$1"; then echo "$VERSION-gpu"; else echo "$VERSION"; fi; }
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
    docker run --rm -v air-muq-models:/models/muq -e HF_HUB_OFFLINE=0 -e HF_HOME=/tmp/hf "angelsyou/air-muq:$VERSION" python -m app.download
    docker run --rm -v air-songformer-models:/models/songformer -e HF_HUB_OFFLINE=0 -e HF_HOME=/tmp/hf "angelsyou/air-songformer:$VERSION" python -m app.download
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
    # one script per service and the progress: cmd/services/
    exec cmd/services/index.sh "$@"
    ;;

  *)
    echo "usage: cmd/services.sh build|weights|up|stop|status|gpu|push [name...]"
    exit 1
    ;;
esac

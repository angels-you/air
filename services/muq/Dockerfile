FROM python:3.11-slim-bookworm
# GPU build (linux/amd64, NVIDIA): --build-arg TORCH_VERSION=2.7.1
# --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
# (CUDA 12.8 wheels: the first that know the RTX 50 / RTX PRO Blackwell
# cards). cmd/services.sh does it with GPU=1.
# torchvision (a dependency of muq) must come from the same index and
# match torch: 0.21.0 for 2.6.0, 0.22.1 for 2.7.1.
ARG TORCH_VERSION=2.6.0
ARG TORCHVISION_VERSION=0.21.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# BAKE_WEIGHTS=1 puts the pinned weights (5.1 GB) into the image; the
# default keeps them in the volume /models/muq filled by `python -m app.download`
ARG BAKE_WEIGHTS=0
# HF_HOME: not under /tmp/.cache, which an emulated build leaves owned by root
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false \
    MUQ_MODELS_DIR=/models/muq HOME=/tmp HF_HOME=/tmp/hf
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION" "torchaudio==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" && pip install -r requirements.txt && pip check
COPY app ./app
RUN useradd --uid 10001 --no-create-home muq && mkdir -p /models/muq && chown 10001:10001 /models/muq && chmod -R a+rX /srv
USER 10001:10001
RUN if [ "$BAKE_WEIGHTS" = "1" ]; then python -m app.download && rm -rf /models/muq/*/.cache; fi
# the server never downloads: the hub is switched off at runtime
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 CMD python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8090/readyz", timeout=4).read()'
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8090", "--workers", "1", "--no-access-log"]

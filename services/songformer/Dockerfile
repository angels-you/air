# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm
# GPU build (linux/amd64, NVIDIA): --build-arg TORCH_VERSION=2.7.1
# --build-arg TORCHVISION_VERSION=0.22.1
# --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
# torchvision (a dependency of muq) must come from the same index and
# match torch: 0.21.0 for 2.6.0, 0.22.1 for 2.7.1.
ARG TORCH_VERSION=2.6.0
ARG TORCHVISION_VERSION=0.21.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# the upstream code, pinned by commit: github.com/ASLP-lab/SongFormer and
# its submodule github.com/minzwon/musicfm
ARG SONGFORMER_COMMIT=139b2aa3b14bd1c6d961d0994e9fc975f1ef7fd5
ARG MUSICFM_COMMIT=b83ebedb401bcef639b26b05c0c8bee1dc2dfe71
# BAKE_WEIGHTS=1 puts the pinned weights (2.8 GB) into the image; the
# default keeps them in the volume /models/songformer filled by
# `python -m app.download`
ARG BAKE_WEIGHTS=0
# HF_HOME: not under /tmp/.cache, which an emulated build leaves owned by root
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false \
    SONGFORMER_MODELS_DIR=/models/songformer SONGFORMER_CODE=/srv/upstream \
    SONGFORMER_CODE_REVISION=$SONGFORMER_COMMIT HOME=/tmp HF_HOME=/tmp/hf
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 ca-certificates curl && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION" "torchaudio==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" && pip install -r requirements.txt && pip check
# only what the inference imports: the model, its post-processing, the
# label table and the configuration; MusicFM as the package `musicfm`
RUN set -eu; \
    mkdir -p /tmp/up upstream/songformer/models upstream/songformer/postprocessing upstream/songformer/dataset upstream/songformer/configs upstream/musicfm; \
    curl -fsSL --retry 5 "https://codeload.github.com/ASLP-lab/SongFormer/tar.gz/$SONGFORMER_COMMIT" | tar -xz -C /tmp/up; \
    src="/tmp/up/SongFormer-$SONGFORMER_COMMIT"; \
    cp "$src/src/SongFormer/models/SongFormer.py" upstream/songformer/models/; \
    cp "$src/src/SongFormer/postprocessing/functional.py" "$src/src/SongFormer/postprocessing/helpers.py" upstream/songformer/postprocessing/; \
    cp "$src/src/SongFormer/dataset/label2id.py" "$src/src/SongFormer/dataset/custom_types.py" upstream/songformer/dataset/; \
    cp "$src/src/SongFormer/configs/SongFormer.yaml" upstream/songformer/configs/; \
    cp "$src/LICENSE" upstream/songformer/LICENSE; \
    curl -fsSL --retry 5 "https://codeload.github.com/minzwon/musicfm/tar.gz/$MUSICFM_COMMIT" | tar -xz -C /tmp/up; \
    src="/tmp/up/musicfm-$MUSICFM_COMMIT"; \
    cp -r "$src/model" "$src/modules" "$src/LICENSE" upstream/musicfm/; \
    rm -rf /tmp/up /tmp/.cache
COPY app ./app
RUN useradd --uid 10001 --no-create-home songformer && mkdir -p /models/songformer && chown 10001:10001 /models/songformer && chmod -R a+rX /srv
USER 10001:10001
RUN if [ "$BAKE_WEIGHTS" = "1" ]; then python -m app.download && rm -rf /models/songformer/*/.cache; fi
# the server never downloads: the hub is switched off at runtime
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 CMD python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8080/readyz", timeout=4).read()'
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

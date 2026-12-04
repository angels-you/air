FROM python:3.11-slim-bookworm
# GPU build (linux/amd64, NVIDIA): --build-arg TORCH_VERSION=2.7.1
# --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
# (CUDA 12.8 wheels: the first that know the RTX 50 / RTX PRO Blackwell
# cards). cmd/services.sh does it with GPU=1.
ARG TORCH_VERSION=2.7.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG MODEL_ID=laion/larger_clap_music_and_speech
ARG MODEL_REVISION=195c3a3e68faebb3e2088b9a79e79b43ddbda76b
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION" && pip install -r requirements.txt
# the weights are baked into the image at the pinned revision: nothing is downloaded at runtime
RUN python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir="/opt/clap-model", allow_patterns=["*.json","*.txt","pytorch_model.bin"])' "$MODEL_ID" "$MODEL_REVISION" \
    && rm -rf /opt/clap-model/.cache
ENV CLAP_MODEL_ID=${MODEL_ID} CLAP_MODEL_REVISION=${MODEL_REVISION} CLAP_MODEL_DIR=/opt/clap-model \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HOME=/tmp
COPY app.py core.py ./
RUN useradd --uid 10001 --no-create-home clap && chmod -R a+rX /opt/clap-model /app
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 CMD python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8080/healthz", timeout=4).read()'
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

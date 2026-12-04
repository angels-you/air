FROM python:3.11-slim-bookworm

# CPU wheels by default; compose.gpu.yaml builds with the CUDA index
# GPU build (linux/amd64, NVIDIA): --build-arg TORCH_VERSION=2.7.1
# --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
# (CUDA 12.8 wheels: the first that know the RTX 50 / RTX PRO Blackwell
# cards). cmd/services.sh does it with GPU=1.
ARG TORCH_VERSION=2.6.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG MERT_MODEL=m-a-p/MERT-v1-95M
# full commit of the model repository: its python files run in this
# container (trust_remote_code), the service checks their sha256 at start
ARG MERT_REVISION=12af15fef9d0ac838c3f475bfbbf26d2060dd4f5

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 \
    MERT_MODEL=${MERT_MODEL} MERT_REVISION=${MERT_REVISION} MERT_MODEL_DIR=/opt/model

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION" && pip install -r requirements.txt

# Weights (CC BY-NC 4.0) and model code baked at build: nothing is
# downloaded at runtime. The fairseq training checkpoint is left out.
RUN python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id=os.environ["MERT_MODEL"], revision=os.environ["MERT_REVISION"], local_dir=os.environ["MERT_MODEL_DIR"], allow_patterns=["config.json","preprocessor_config.json","configuration_MERT.py","modeling_MERT.py","pytorch_model.bin","README.md"])' \
    && rm -rf /opt/model/.cache /opt/hf \
    && useradd --uid 10001 --create-home mert \
    && mkdir -p /opt/hf && chown -R mert:mert /opt/hf \
    && chmod -R a+rX,go-w /opt/model

COPY app/ app/

# the build fails when the downloaded code or weights are not the reviewed ones
RUN HF_MODULES_CACHE=/tmp/hf-modules python -c 'import app.main as m; m.verify(m.MODEL_DIR)' && rm -rf /tmp/hf-modules

# the code of the model is copied here before import: must be writable
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_MODULES_CACHE=/tmp/hf-modules MERT_DEVICE=cpu MERT_THREADS=4
USER mert
EXPOSE 8080

# the port answers only after the model is loaded and ran a forward pass
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/readyz', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

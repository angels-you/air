FROM python:3.11-slim-bookworm

# cpu wheels by default
# GPU build (linux/amd64, NVIDIA): --build-arg TORCH_VERSION=2.7.1
# --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
# (CUDA 12.8 wheels: the first that know the RTX 50 / RTX PRO Blackwell
# cards). cmd/services.sh does it with GPU=1.
ARG TORCH_VERSION=2.5.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# the weights of this model are baked into the image: no download at runtime
ARG DEMUCS_MODEL=htdemucs

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/models DEMUCS_MODEL=${DEMUCS_MODEL} DEMUCS_WORK_DIR=/work

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION" "torchaudio==$TORCH_VERSION" \
    && pip install -r requirements.txt && pip check

RUN groupadd -g 10001 demucs && useradd -u 10001 -g 10001 -M demucs \
    && mkdir -p /models /work && chown -R 10001:10001 /models /work

USER 10001:10001

# torch.hub checks the sha256 prefix of the file name; later starts read the cache only
RUN python -c "import sys; from demucs.pretrained import get_model; get_model(sys.argv[1])" "$DEMUCS_MODEL"

COPY service/ /app/service/

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/readyz', timeout=4).close()"]
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

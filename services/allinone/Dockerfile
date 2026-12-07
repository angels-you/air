# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm
ARG TORCH_VERSION=2.6.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG ALLINONE_MODEL=harmonix-all
# HOME holds the demucs weights (~/.cache/demucs-infer), TORCH_HOME the structure weights
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HOME=/models TORCH_HOME=/models/torch \
    MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
    ALLINONE_MODEL=${ALLINONE_MODEL} ALLINONE_WORK=/work OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --upgrade pip && pip install --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION" && \
    pip install -r requirements.txt && pip check && \
    python -c 'import allin1_infer, demucs_infer, torch; print(allin1_infer.__version__, demucs_infer.__version__, torch.__version__)'
RUN useradd --home-dir /models --uid 10001 app && mkdir -p /models /work && chown -R app:app /models /work
COPY app/ /app/app/
USER app
# htdemucs is fetched here, with the size and the sha256 checked and a cut
# download repeated: the loader of demucs-infer reads the stream once and
# fails the build on a short read. It finds this file and only verifies it.
ARG HTDEMUCS_URL=https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th
ARG HTDEMUCS_SHA256=8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4
RUN python - "$HTDEMUCS_URL" "$HTDEMUCS_SHA256" /models/.cache/demucs-infer <<'PY'
import hashlib, os, sys, time, urllib.request

url, want, folder = sys.argv[1:4]
os.makedirs(folder, exist_ok=True)
path = os.path.join(folder, url.rsplit("/", 1)[1])
for attempt in range(1, 7):
    try:
        digest, size = hashlib.sha256(), 0
        with urllib.request.urlopen(url, timeout=60) as source, open(path + ".tmp", "wb") as target:
            total = int(source.headers.get("Content-Length") or 0)
            while chunk := source.read(1 << 20):
                target.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if total and size != total:
            raise IOError(f"short read: {size} of {total} bytes")
        if digest.hexdigest() != want:
            raise IOError(f"sha256 {digest.hexdigest()}, expected {want}")
        os.replace(path + ".tmp", path)
        print(f"htdemucs: {size} bytes, sha256 ok (attempt {attempt})")
        break
    except Exception as error:
        print(f"htdemucs: attempt {attempt} failed: {error}", flush=True)
        time.sleep(10)
else:
    sys.exit("htdemucs: download failed")
PY
# the weights are baked in (8 structure folds, sha256 checked, and htdemucs): no download at runtime
RUN ALLINONE_DEVICE=cpu python -c 'from app import main; main.load()' && ls -la /models/torch/hub/checkpoints /models/.cache/demucs-infer
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/readyz',timeout=3)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8090", "--workers", "1"]

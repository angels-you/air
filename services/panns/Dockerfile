FROM python:3.11-slim-bookworm
# GPU build (linux/amd64, NVIDIA): --build-arg TORCH_VERSION=2.7.1
# --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
# (CUDA 12.8 wheels: the first that know the RTX 50 / RTX PRO Blackwell
# cards). cmd/services.sh does it with GPU=1.
ARG TORCH_VERSION=2.7.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/home/panns MPLCONFIGDIR=/tmp/matplotlib MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 panns
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX" \
    && pip install --no-cache-dir -r requirements.txt
RUN mkdir -p /home/panns/panns_data \
    && curl -fL --retry 20 --retry-all-errors --retry-delay 5 -C - 'https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1' -o '/home/panns/panns_data/Cnn14_mAP=0.431.pth' \
    && echo '541141fa2ee191a88f24a3219fff024e  /home/panns/panns_data/Cnn14_mAP=0.431.pth' | md5sum -c - \
    && echo '0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31  /home/panns/panns_data/Cnn14_mAP=0.431.pth' | sha256sum -c - \
    && curl -fL --retry 5 --retry-all-errors 'https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv' -o /home/panns/panns_data/class_labels_indices.csv \
    && echo 'cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429  /home/panns/panns_data/class_labels_indices.csv' | sha256sum -c - \
    && python -c 'import csv; p="/home/panns/panns_data/class_labels_indices.csv"; rows=list(csv.DictReader(open(p))); assert len(rows)==527 and all(int(r["index"])==i for i,r in enumerate(rows))' \
    && chmod -R a+rX /home/panns/panns_data
COPY app ./app
USER panns
EXPOSE 8080
HEALTHCHECK --start-period=120s --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/readyz',timeout=3)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

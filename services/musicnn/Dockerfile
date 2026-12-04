FROM python:3.11-slim-bookworm
# musicnn 0.1.0 from PyPI: the code and the MSD_musicnn / MTT_musicnn checkpoints in one wheel
ARG MUSICNN_VERSION=0.1.0
ARG MUSICNN_SHA256=f38a4890c648c1ddbb141c5d96d2b0a8cfcd36746002d896989f7b88beb65cfa
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2 TF_ENABLE_ONEDNN_OPTS=1 \
    OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/numba HOME=/tmp
# oneDNN stays on: on linux/arm64 the convolutions of the model are 2.5 times slower without it
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates libgomp1 libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
# --no-deps: the wheel pins numpy<1.17, which no supported Python has; the code itself runs on
# TensorFlow 2 through tf.compat.v1. The hash pins the weights: nothing is downloaded at runtime.
RUN echo "musicnn==${MUSICNN_VERSION} --hash=sha256:${MUSICNN_SHA256}" > /tmp/musicnn.txt \
    && pip install --no-deps --require-hashes --only-binary :all: -r /tmp/musicnn.txt && rm /tmp/musicnn.txt
COPY app ./app
RUN useradd --uid 10001 --no-create-home musicnn && chmod -R a+rX /srv
USER 10001:10001
# restores both checkpoints and runs them: the build fails when TensorFlow and the weights do not fit
RUN python -m app.smoke --models MSD_musicnn,MTT_musicnn
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/healthz', timeout=4).read()"
# one worker: the models are loaded once and one track is analyzed at a time
CMD ["gunicorn", "--bind", "0.0.0.0:8090", "--workers", "1", "--threads", "4", "--timeout", "900", "--access-logfile", "-", "app.server:app"]

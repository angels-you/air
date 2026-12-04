# essentia-tensorflow has Linux wheels for x86_64 only (no aarch64 wheel of
# essentia at all on PyPI): build and run this image as linux/amd64.
FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=2 \
    ESSENTIA_MODELS_DIR=/models/essentia
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 worker && useradd -u 10001 -g worker -M -s /usr/sbin/nologin worker \
    && mkdir -p /models/essentia && chown -R 10001:10001 /models
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c 'import essentia.standard as es; es.RhythmExtractor2013(); es.TensorflowPredictEffnetDiscogs; es.TensorflowPredict2D'
COPY app/ /app/
COPY LICENSE /app/LICENSE
# The weights (CC BY-NC-SA 4.0) are not part of the image by default: they
# live in the /models volume, installed once with `python download.py`.
# BAKE_MODELS="core musicnn" downloads them at build time instead.
ARG BAKE_MODELS=""
RUN if [ -n "$BAKE_MODELS" ]; then python download.py $BAKE_MODELS && chown -R 10001:10001 /models; fi
USER 10001:10001
VOLUME /models
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ready', timeout=3)"]
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

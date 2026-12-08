# CPU image of the whisper service, linux/amd64 and linux/arm64.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models HF_HUB_DISABLE_TELEMETRY=1 ORT_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

# The weights are baked into the image: the container never downloads them.
# base is for the language of the vocals (/v1/language). For the lyrics
# (/v1/transcribe): --build-arg WHISPER_MODEL=small or large-v3-turbo (a name of faster-whisper).
ARG WHISPER_MODEL=base
RUN python -c "from faster_whisper.utils import download_model; print(download_model('${WHISPER_MODEL}'))" \
    && chmod -R a+rX /models

RUN groupadd -g 10001 whisper && useradd -u 10001 -g whisper -m whisper
COPY app ./app
USER whisper

ENV WHISPER_MODEL=${WHISPER_MODEL} WHISPER_OFFLINE=true HF_HUB_OFFLINE=1
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/readyz', timeout=3)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

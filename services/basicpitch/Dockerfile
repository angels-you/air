# Basic Pitch note transcription service. CPU only, linux/amd64 and linux/arm64.
FROM python:3.11-slim-bookworm
ARG BASIC_PITCH_VERSION=0.4.0
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HOME=/home/basicpitch NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 basicpitch
WORKDIR /srv
COPY requirements.txt .
# basic-pitch without its dependencies: its metadata asks for TensorFlow on
# Linux, the service runs the ONNX model that ships inside the wheel.
RUN pip install -r requirements.txt \
    && pip install --no-deps "basic-pitch==${BASIC_PITCH_VERSION}"
# The Linux build of onnxruntime carries a telemetry client: keep it off.
ENV ORT_DISABLE_TELEMETRY=1
COPY app ./app
# Fail the build when the bundled ONNX model does not load on this platform.
RUN python -c "from app.engine import Engine; e = Engine(1, 1); print(e.version, e.runtime)"
USER basicpitch
EXPOSE 8080
HEALTHCHECK --start-period=60s --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/readyz',timeout=3)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

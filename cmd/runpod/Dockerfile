# syntax=docker/dockerfile:1
# The build context is services/clap. Match the Python version of pytorch/pytorch.
FROM python:3.11-slim-bookworm AS deps
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir --target /extra -r /tmp/requirements.txt imageio-ffmpeg==0.6.0 \
    && mv /extra/imageio_ffmpeg/binaries/ffmpeg-linux* /extra/bin/ffmpeg \
    && chmod 755 /extra/bin/ffmpeg

# Reuse AIR's offline checkpoint. Do not ship the CPU installation of torch.
FROM angelsyou/air-clap:1.0.0@sha256:fe5531776b91c4d43823673e17993cfa06266a5b7c51e3606ea76e478e677922 AS cpu
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime@sha256:c16f4c749e2d9e96878875cdf6cc45cddda1d1a36fddd371dd6f2360f1b6e2a2
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/extra PATH=/extra/bin:${PATH} \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false HOME=/tmp CUDA_CACHE_PATH=/tmp/nv \
    CLAP_DEVICE=cuda CLAP_MODEL_DIR=/opt/clap-model \
    CLAP_MODEL_ID=laion/larger_clap_music_and_speech CLAP_MODEL_REVISION=195c3a3e68faebb3e2088b9a79e79b43ddbda76b
COPY --link --from=deps /extra /extra
COPY --link --from=cpu --chown=10001:10001 /opt/clap-model /opt/clap-model
COPY --link app.py core.py /app/
USER 10001:10001
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "app:app", "--app-dir", "/app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]

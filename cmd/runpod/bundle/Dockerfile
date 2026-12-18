# syntax=docker/dockerfile:1
# Build from the AIR repository root. Use the pinned Python 3.11 installations.
ARG RUNTIME=runtime
ARG STRUCTURE=angelsyou/air-allinone:1.0.0@sha256:a1416482ce6d9c67b515cc7692f7137d0de19468a21913762652e1b1f05c87db
ARG SPEECH=angelsyou/air-whisper:1.0.0@sha256:44ba85e2a426327f3f0fab05294119cdd330e4b446ed0e7d1b25365bc2cae667
ARG CLAP=angelsyou/air-clap:runpod-2.0.0-gpu@sha256:d6510ec8239a9195d006b2978555964f59257cdd8128176b8eb0bebd24e10888
FROM ${STRUCTURE} AS structure
USER root
WORKDIR /usr/local/lib/python3.11/site-packages
# Keep the CLAP versions of torch, NumPy, transformers dependencies and FastAPI.
RUN set -e; mkdir /bundle; for item in *; do \
    case "$item" in torch*|functorch*|numpy*|fastapi*|starlette*|pydantic*|uvicorn*|pip*|setuptools*|multipart*|python_multipart*|__pycache__|*.pth) continue;; esac; \
    cp -a "$item" /bundle/; done
FROM ${SPEECH} AS speech
USER root
WORKDIR /usr/local/lib/python3.11/site-packages
RUN mkdir /bundle && cp -a av av.* ctranslate2 ctranslate2.* ctranslate2-* faster_whisper* onnxruntime* google protobuf* flatbuffers* /bundle/
RUN cp -aL /models/hub/models--Systran--faster-whisper-small/snapshots/* /whisper && test -s /whisper/model.bin
FROM ${CLAP} AS runtime
ENV LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/nvidia/cublas/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/conda/lib:${LD_LIBRARY_PATH} \
    PYTHONPATH=/app:/extra:/bundle HF_HOME=/models WHISPER_OFFLINE=true WHISPER_MODEL=/models/whisper-small \
    WHISPER_DEVICE=cuda WHISPER_COMPUTE_TYPE=float16 ALLINONE_DEVICE=cuda ALLINONE_MAX_SECONDS=600 \
    CLAP_MAX_SECONDS=600 TORCH_HOME=/tmp/torch MPLCONFIGDIR=/tmp/mpl NUMBA_CACHE_DIR=/tmp/numba \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 ORT_DISABLE_TELEMETRY=1
COPY --link --from=structure /bundle/ /bundle/
COPY --link --from=speech /bundle/ /bundle/
COPY --link --from=speech /whisper/ /models/whisper-small/
# No Harmonix weights in any published layer. Validate them from the upstream manifest at startup.
COPY --link --from=structure --chown=10001:10001 /models/.cache/demucs-infer/ /tmp/.cache/demucs-infer/
COPY --link services/allinone/app/main.py /app/structure.py
COPY --link services/whisper/app/ /app/speech/
USER 10001:10001
FROM ${RUNTIME} AS worker
COPY --link cmd/runpod/bundle/spectra.py /app/spectra.py
COPY --link cmd/runpod/bundle/worker.py /app/worker.py
CMD ["python","-m","uvicorn","worker:app","--app-dir","/app","--host","0.0.0.0","--port","8080","--no-access-log"]

# syntax=docker/dockerfile:1
# air: the static air binary plus ffmpeg, ffprobe and fpcalc (Chromaprint)
# with only their libraries, the json configuration, the prompts and the
# schemas, on scratch. No nats server, database, python or gpu: the local
# ML models run in their own images (services/<name>, cmd/services.sh).
# Build from the repository root:
#   docker build -f cmd/Dockerfile -t angelsyou/air .

# --- air: a static binary --------------------------------------------------------
FROM --platform=$BUILDPLATFORM golang:1.26.3-alpine3.23 AS build
ARG TARGETOS
ARG TARGETARCH
WORKDIR /src

# modules first: cached while only the code changes
COPY go.mod go.sum ./
RUN --mount=type=cache,target=/go/pkg/mod go mod download

# the binary
COPY . .
RUN --mount=type=cache,target=/go/pkg/mod --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH go build -trimpath -ldflags="-s -w" -o /out/air ./cmd/reporter

# --- tools: alpine ffmpeg and chromaprint, gathered into /rootfs -----------------
FROM alpine:3.23.8 AS tools

# ffmpeg with flac, lame (mp3), opus, vorbis; chromaprint brings fpcalc
RUN apk add --no-cache ffmpeg chromaprint ca-certificates

# the binaries with the libraries ldd names (the loader included, so each
# architecture finds its own paths); the user and the writable temp folder
RUN set -eu; \
    mkdir -p /rootfs/etc/ssl/certs /rootfs/tmp/reporter; \
    for f in /usr/bin/ffmpeg /usr/bin/ffprobe /usr/bin/fpcalc; do \
      cp -a --parents "$f" /rootfs; \
      ldd "$f" | awk '/=>/ {print $3} !/=>/ && /^\t\// {print $1}' | while read lib; do \
        [ -e "$lib" ] && cp -aL --parents "$lib" /rootfs; \
      done; \
    done; \
    cp /etc/ssl/certs/ca-certificates.crt /rootfs/etc/ssl/certs/; \
    echo "air:x:10001:10001:air:/nonexistent:/sbin/nologin" > /rootfs/etc/passwd; \
    echo "air:x:10001:" > /rootfs/etc/group; \
    chown 10001:10001 /rootfs/tmp/reporter; \
    chmod 700 /rootfs/tmp/reporter; \
    chmod 1777 /rootfs/tmp

# --- run: scratch ----------------------------------------------------------------
FROM scratch
COPY --from=tools /rootfs /
COPY --from=build /out/air /usr/local/bin/air
COPY config  /etc/reporter/config
COPY prompts /etc/reporter/prompts
COPY schemas /etc/reporter/schemas

# the version in the start log, the reports and the user agent
ARG VERSION=dev
ARG REVISION=""
ARG CREATED=""
ENV AIR_VERSION=$VERSION PATH=/usr/local/bin:/usr/bin

LABEL org.opencontainers.image.title="air" \
      org.opencontainers.image.description="AIR Music Reporter: NATS worker that analyzes tracks (technical, music, summary, lyrics, similarity, embeddings)" \
      org.opencontainers.image.vendor="Music Angels" \
      org.opencontainers.image.url="https://angels.you" \
      org.opencontainers.image.source="https://github.com/angels-you/air" \
      org.opencontainers.image.version="$VERSION" \
      org.opencontainers.image.revision="$REVISION" \
      org.opencontainers.image.created="$CREATED"

# every key has its default in the code (internal/config): the image sets
# none. /tmp/reporter holds the audio of running jobs only; mount a volume
# or tmpfs there (the model services get the audio over HTTP, nothing is shared).
# Mount your own config/pricing.json and config/profiles.json over
# /etc/reporter/config to set prices and profiles.
USER 10001:10001
VOLUME ["/tmp/reporter"]
# 8080 health and metrics; 11000 the check page when PORT=11000; 9090 gRPC
# when GRPC_PORT=9090
EXPOSE 8080 11000 9090
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD ["air", "health"]
ENTRYPOINT ["air"]

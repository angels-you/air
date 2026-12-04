#!/usr/bin/env bash
# test.sh: vet and every test with the race detector. ffmpeg, ffprobe and
# nats-server in PATH enable the audio and NATS tests (skipped otherwise).
# The model services have their own tests: services/<name>/tests (pytest).
#   cmd/test.sh
set -euo pipefail
cd "$(dirname "$0")/.."

go vet ./...
go test -race -count=1 ./...

#!/usr/bin/env bash
# job.sh: publishes a test job to the local nats of cmd/run.sh and prints
# the report (nats-box in the air-dev network, no local nats cli needed).
#   cmd/job.sh <audio url> [track id] [profile] [providers]
#   cmd/job.sh https://storage.example.com/song.flac 1001 technical
#   cmd/job.sh https://storage.example.com/song.flac 1001 custom ffmpeg,librosa,openai_summary
set -euo pipefail

URL=${1:?usage: cmd/job.sh <audio url> [track id] [profile] [providers]}
ID=${2:-1}
PROFILE=${3:-}
PROVIDERS=${4:-}
JOB_ID="report-$ID-$(date +%s)"
NETWORK=air-dev
NATS=${NATS_URL:-nats://air-nats:4222}
IN=${NATS_IN:-music.report.in}
OUT=${NATS_OUT:-music.report.out}
STREAM_OUT=${NATS_STREAM_OUT:-REPORTER_OUT}

# the options
OPTIONS="\"profile\":\"$PROFILE\""
if [ -n "$PROVIDERS" ]; then
  OPTIONS="$OPTIONS,\"providers\":[\"${PROVIDERS//,/\",\"}\"]"
fi
JOB="{\"job_id\":\"$JOB_ID\",\"id\":$ID,\"url\":\"$URL\",\"created\":$(date +%s),\"options\":{$OPTIONS}}"

nats() {
  docker run --rm --network "$NETWORK" natsio/nats-box:latest nats -s "$NATS" "$@"
}

nats pub "$IN" "$JOB" >/dev/null
echo "published $JOB_ID; waiting for the report..."

# the newest report with this job id
for _ in $(seq 1 300); do
  REPORT=$(nats stream get "$STREAM_OUT" --last-for "$OUT" 2>/dev/null || true)
  if echo "$REPORT" | grep -q "\"$JOB_ID\""; then
    echo "$REPORT"
    exit 0
  fi
  sleep 3
done

echo "no report for $JOB_ID yet: docker logs air"
exit 1

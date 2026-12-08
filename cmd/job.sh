#!/usr/bin/env bash
# job.sh: publishes a test job to the local nats of cmd/run.sh, waits for
# the end of the job and prints every part of its report (nats-box in the
# air-dev network, no local nats cli needed).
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
IN=${NATS_IN:-ai.air.in}
RESULT=${NATS_RESULT:-ai.air.result}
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
echo "published $JOB_ID; waiting for the end of the job..."

# the newest message of a part subject, when it is of this job
part() {
  local msg
  msg=$(nats stream get "$STREAM_OUT" --last-for "$RESULT.$1" 2>/dev/null || true)
  if echo "$msg" | grep -q "\"$JOB_ID\""; then
    echo "$msg"
    return 0
  fi
  return 1
}

for _ in $(seq 1 300); do
  if part complete >/dev/null; then
    for name in base fingerprint tone struct lyrics genres mood sum similar vectors complete; do
      echo "--- $RESULT.$name"
      part "$name" || echo "(the newest message is of another job)"
    done
    exit 0
  fi
  sleep 3
done

echo "no end of $JOB_ID yet: docker logs air"
exit 1

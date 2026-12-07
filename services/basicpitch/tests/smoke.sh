#!/bin/sh
# Smoke test of a running service: a C major scale of sine tones must come back as its notes.
set -eu
BASE_URL=${BASICPITCH_URL:-http://127.0.0.1:20010}
AUTH="Authorization: Bearer ${BASICPITCH_API_KEY:-}"
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT
i=0
for f in 261.63 293.66 329.63 349.23 392.00 440.00 493.88 523.25; do
  i=$((i+1))
  ffmpeg -hide_banner -loglevel error -f lavfi -i "sine=frequency=$f:duration=0.6" -af "afade=t=in:d=0.02,afade=t=out:st=0.5:d=0.1" "$D/$i.wav"
  echo "file '$D/$i.wav'" >> "$D/list.txt"
done
ffmpeg -hide_banner -loglevel error -f concat -safe 0 -i "$D/list.txt" "$D/scale.wav"
curl --fail --silent --show-error "$BASE_URL/healthz" > /dev/null
curl --fail --silent --show-error "$BASE_URL/readyz" > /dev/null
curl --fail --silent --show-error -H "$AUTH" -H 'Content-Type: application/octet-stream' \
  --data-binary @"$D/scale.wav" "$BASE_URL/v1/transcribe?bends=true" > "$D/result.json"
code=$(curl --silent -o /dev/null -w '%{http_code}' -H "$AUTH" -H 'Content-Type: application/octet-stream' --data-binary 'not audio' "$BASE_URL/v1/transcribe")
[ "$code" = 422 ] || { echo "garbage upload answered $code, want 422"; exit 1; }
python3 - "$D/result.json" <<'PY'
import base64, json, sys
r = json.load(open(sys.argv[1]))
s = r["stats"]
pitches = [n["pitch"] for n in r["notes"]]
assert abs(r["duration"] - 4.8) < 0.05, r["duration"]
assert pitches == [60, 62, 64, 65, 67, 69, 71, 72], pitches
assert s["note_count"] == 8 and s["pitch_min_note"] == "C4" and s["pitch_max_note"] == "C5", s
assert len(s["pitch_class_histogram"]) == 12 and abs(sum(s["pitch_class_histogram"]) - 1) < 0.01
assert s["key_estimate"] is None  # fewer than 24 notes: no key guess
assert s["pitch_bend_share"] == 0, s["pitch_bend_share"]
assert base64.b64decode(r["midi_base64"])[:4] == b"MThd"
print("Basic Pitch smoke test passed:", r["model"], r["version"], r["runtime"], r["elapsed_ms"], "ms")
PY

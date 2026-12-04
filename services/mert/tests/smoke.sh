#!/bin/sh
# Smoke test of a running service: MERT_URL=http://127.0.0.1:8080 tests/smoke.sh
set -eu
BASE_URL=${MERT_URL:-http://127.0.0.1:8080}
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT
ffmpeg -hide_banner -loglevel error -f lavfi -i 'sine=frequency=440:duration=12' "$D/tone.wav"
curl --fail --silent --show-error "$BASE_URL/readyz" > /dev/null
curl --fail --silent --show-error -H "Authorization: Bearer ${MERT_API_KEY:-}" "$BASE_URL/v1/info" > "$D/info.json"
curl --fail --silent --show-error -H "Authorization: Bearer ${MERT_API_KEY:-}" -H 'Content-Type: application/octet-stream' --data-binary @"$D/tone.wav" "$BASE_URL/v1/embed?segments=true&segment_seconds=5" > "$D/result.json"
python3 - "$D" <<'PY'
import json, math, pathlib, sys
p = pathlib.Path(sys.argv[1])
r = json.loads((p / 'result.json').read_text())
i = json.loads((p / 'info.json').read_text())
assert r['dimensions'] == i['dimensions'] == len(r['embedding']) == 768
assert r['revision'] == i['revision'] and len(r['revision']) == 40
assert abs(r['duration'] - 12) < 0.01 and r['windows'] == 3 and len(r['segments']) == 3
assert all(math.isfinite(x) for x in r['embedding'])
assert abs(math.sqrt(sum(x * x for x in r['embedding'])) - 1) < 1e-4
print('mert smoke test passed:', r['model'], r['revision'][:12], r['layer'], r['dimensions'], r['elapsed_ms'], 'ms')
PY

"""Benchmark the isolated four-model endpoint. Requires Python 3 and requests."""
import argparse
import json
import math
import os
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

DICTS = ("genres", "moods", "instruments", "vocals", "activities", "eras")
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "out/runpod/bundle"


def key():
    secret = os.getenv("RUNPOD_API")
    if not secret:
        lines = (ROOT / "cmd/runpod/.env").read_text().splitlines()
        secret = next((v.strip().strip("'\"") for k, _, v in map(split_line, lines) if k.strip() == "RUNPOD_API"), "")
    if not secret:
        raise ValueError("missing RUNPOD_API")
    return secret


def split_line(line):
    return line.partition("=")


def checked(response):
    if response.status_code != 200:
        raise RuntimeError(f"unexpected HTTP {response.status_code}")
    return response.json()


def ready(session, url):
    """Only GET can be repeated while the GPU starts."""
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        try:
            response = session.get(url + "/info", timeout=(6, 12), allow_redirects=False)
            if response.status_code not in (502, 503, 504):
                data = checked(response)
                if data.get("bundle") != "air-four-v2" or data.get("device") != "cuda":
                    raise RuntimeError("wrong worker")
                return data
            retry = response.headers.get("Retry-After", "")
            delay = int(retry) if retry.isdecimal() else 8
            if time.monotonic() + delay >= deadline:
                break
            print("waiting for GPU", response.status_code, flush=True)
            time.sleep(max(5, delay))
        except requests.Timeout:
            print("waiting for GPU (probe timeout)", flush=True)
            time.sleep(2)
    raise RuntimeError("worker did not become ready")


def validate(result, device):
    """Require four results without treating a silent vocal stem as an error."""
    tags = result["clap"]
    vector = tags["embedding"]
    if result["info"]["device"] != device or tags["device"] != device or result["whisper"]["device"] != device:
        raise ValueError("unexpected device")
    if len(vector) != 512 or abs(math.hypot(*vector) - 1) > 0.002 or any(not tags["tags"][k] for k in DICTS):
        raise ValueError("bad embedding or tags")
    if set(result["demucs"]["energy_share"]) != {"bass", "drums", "other", "vocals"}:
        raise ValueError("missing stems")
    if not result["allinone"]["segments"] or result["whisper"]["task"] != "transcribe":
        raise ValueError("missing analysis")
    if device == "cuda" and result["peak_device_mib"] <= 0:
        raise ValueError("missing GPU memory reading")


def run(endpoint, files):
    if not re.fullmatch(r"[a-z0-9-]{1,63}", endpoint):
        raise ValueError("expected endpoint ID")
    meta = json.loads(Path(__file__).with_name("endpoint.json").read_text())
    session = requests.Session()
    session.headers["Authorization"] = "Bearer " + key()
    target = checked(session.get("https://api.runpod.io/v2/serverless/" + endpoint,
                                 timeout=15, allow_redirects=False))
    for field in ("name", "type", "image"):
        if target[field] != meta[field]:
            raise ValueError("not the four-model test endpoint")
    url = f"https://{endpoint}.api.runpod.ai/v1"
    for f in files:
        if not f.is_file() or f.suffix != ".mp3" or not 0 < f.stat().st_size <= 29_000_000:
            raise ValueError("expected prepared MP3 up to 29 MB")
    opts = {"dictionaries": {k: json.loads((ROOT / f"prompts/{k}.json").read_text())["labels"] for k in DICTS}}
    folder = OUT / endpoint / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True, mode=0o700)
    print("results", folder.relative_to(OUT), flush=True)
    start = time.monotonic()
    info = ready(session, url)
    init = time.monotonic() - start
    print("ready", info["accelerator"], round(init, 2), "s", flush=True)
    measurements = []
    for i, path in enumerate(files, 1):
        tick = time.monotonic()
        with path.open("rb") as audio:
            response = session.post(url + "/analyze", files={"audio": ("audio.mp3", audio, "audio/mpeg")},
                                    data={"options": json.dumps(opts)}, timeout=(10, 320), allow_redirects=False)
        seconds = time.monotonic() - tick
        result = checked(response)
        validate(result, "cuda")
        result.update(input_file=path.name, request_ms=round(seconds * 1000))
        (folder / f"{i:02}.json").write_text(json.dumps(result, ensure_ascii=False))
        measurements.append(seconds)
        print(i, path.name, round(seconds, 2), "s", result["timings_ms"], result["peak_device_mib"], "MiB",
              "BPM", result["allinone"]["bpm"], "words", result["whisper"]["word_count"], flush=True)
    stats = dict(ready_s=round(init, 3), total_s=round(time.monotonic() - start, 3),
                 count=len(files), mean_request_s=round(statistics.mean(measurements), 3), info=info)
    (folder / "series.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint")
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    run(args.endpoint, args.audio)

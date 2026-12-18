"""Summarize saved CPU/GPU measurements without exporting lyrics or audio."""
import argparse
import difflib
import json
import math
import statistics
from pathlib import Path

from bench import DICTS, OUT, validate


def compare(gpu, cpu):
    """Measure agreement on identical inputs, not accuracy against human annotations."""
    left, right = gpu["clap"], cpu["clap"]
    tags = {}
    for name in DICTS:
        a = {v["label"] for v in left["tags"][name][:3]}
        b = {v["label"] for v in right["tags"][name][:3]}
        tags[name] = len(a & b)
    ga, ca = gpu["allinone"], cpu["allinone"]
    same_labels = [s["label"] for s in ga["segments"]] == [s["label"] for s in ca["segments"]]
    boundaries = [abs(a[k] - b[k]) for a, b in zip(ga["segments"], ca["segments"]) for k in ("start", "end")]
    stems, ref = gpu["demucs"]["energy_share"], cpu["demucs"]["energy_share"]
    deltas = [abs(v - ref[k]) for k, v in stems.items() if v is not None and ref[k] is not None]
    a, b = left["embedding"], right["embedding"]
    gt, ct = gpu["whisper"]["text"].casefold().split(), cpu["whisper"]["text"].casefold().split()
    return {
        "speedup": round(cpu["elapsed_ms"] / gpu["elapsed_ms"], 2),
        "clap_cosine": round(sum(x*y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b)), 6),
        "top3_common": tags,
        "max_energy_share_delta": round(max(deltas), 6) if len(deltas) == len(stems) else None,
        "same_bpm": ga["bpm"] == ca["bpm"],
        "same_structure_labels": same_labels,
        "max_boundary_delta_s": round(max(boundaries), 3) if same_labels else None,
        "same_language": gpu["whisper"]["language"] == cpu["whisper"]["language"],
        "word_sequence_similarity": round(difflib.SequenceMatcher(None, gt, ct, autojunk=False).ratio(), 3)
                                    if gt or ct else None,
    }


def summarize(folder, baseline=None):
    series = json.loads((folder / "series.json").read_text())
    rows = []
    for i in range(1, series["count"] + 1):
        result = json.loads((folder / f"{i:02}.json").read_text())
        validate(result, "cuda")
        if result["info"]["accelerator"] != series["info"]["accelerator"]:
            raise ValueError("accelerator changed during the series")
        name = Path(result["input_file"]).name
        row = {k: result[k] for k in ("duration", "request_ms", "elapsed_ms", "peak_device_mib", "timings_ms")}
        row.update(file=name, bpm=result["allinone"]["bpm"], sections=len(result["allinone"]["segments"]),
                   language=result["whisper"]["language"], words=result["whisper"]["word_count"])
        ref = OUT / "cpu" / (Path(name).stem + ".json")
        if ref.is_file():
            cpu = json.loads(ref.read_text())
            validate(cpu, "cpu")
            if abs(cpu["duration"] - row["duration"]) > 0.1:
                raise ValueError("CPU reference duration differs")
            row["agreement"] = compare(result, cpu)
        if baseline:
            previous = json.loads((baseline / f"{i:02}.json").read_text())
            validate(previous, "cuda")
            if previous["input_file"] != name or abs(previous["duration"] - row["duration"]) > 0.1:
                raise ValueError("different track or order in baseline")
            row["baseline_agreement"] = compare(result, previous)
        rows.append(row)
    times = sorted(r["request_ms"] for r in rows)
    return {
        "accelerator": series["info"]["accelerator"], "bundle": series["info"]["bundle"],
        "count": len(rows), "total_s": series["total_s"], "ready_s": series["ready_s"],
        "audio_s": round(sum(r["duration"] for r in rows), 3),
        "worker_mean_ms": round(statistics.mean(r["elapsed_ms"] for r in rows)),
        "request_mean_ms": round(statistics.mean(times)), "request_median_ms": statistics.median(times),
        "request_p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        "peak_device_mib": max(r["peak_device_mib"] for r in rows),
        "mean_ms": {k: round(statistics.mean(r["timings_ms"][k] for r in rows)) for k in rows[0]["timings_ms"]},
        "tracks": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--baseline", type=Path, help="previous GPU series with identical files in the same order")
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder, args.baseline), ensure_ascii=False, indent=2))

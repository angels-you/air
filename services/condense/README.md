# AIR condense service

Local CPU-only HTTP service of AIR: the cut list of a shorter version of a track. Parts that repeat (a second and third chorus, a verse over the same backing, a looped phrase) are found and one occurrence of each is kept; parts that sound once (intro, bridge, solo, outro) stay. The shorter version is what AIR feeds to the embedding and tagging models and to the multimodal LLMs instead of the whole track.

- The service answers with times only. The caller cuts the audio from the original with ffmpeg.
- No model weights, no downloads, no network access at runtime. Nothing is trained and nothing is stored: the upload lives in a temporary folder for the time of the request.
- Built on [librosa](https://librosa.org/) 1.0.1 (STFT, mel and chroma filters, onset strength, beat tracker); the comparison of sequences and the choice of what to keep are in `condense.py`.
- The Go client is `client/`; the cut list it returns is checked by `Result.Valid`.

## Run

```bash
docker compose up -d --build
curl http://127.0.0.1:20012/ready
```

The way the other services of AIR are run in development (network `air-dev`, read-only root, no capabilities):

```bash
docker build -t angelsyou/air-condense:dev services/condense
docker run -d --name air-condense --network air-dev --read-only --cap-drop ALL \
  --security-opt no-new-privileges:true --init --memory 2g --restart unless-stopped \
  --tmpfs /tmp:size=1g,mode=1777 -p 127.0.0.1:20012:8080 angelsyou/air-condense:dev
```

Native (Python 3.12 is required by librosa 1.0):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 20012 --workers 1
```

`ffmpeg` must be in `PATH` (or `FFMPEG_PATH`).

Go tool (exercises the Go client), a table or the JSON answer:

```bash
go run ./services/condense/cmd/condense -url http://127.0.0.1:20012 audio_22050_mono.wav
go run ./services/condense/cmd/condense -json -block 10 -threshold 0.75 -min-keep 45 audio_22050_mono.wav
```

Tests: `go test ./services/condense/...` and, in the venv with `pytest` and `httpx` added, `python -m pytest tests` (synthetic signals, no music files).

## HTTP API

| Route | Meaning |
|---|---|
| `GET /health` | the process is alive |
| `GET /ready` | 200 after the warm-up (numba kernels compiled), 503 `not_ready` before, 503 `model_unavailable` when the warm-up failed |
| `POST /v1/condense` | body: raw audio bytes, `Content-Type: application/octet-stream`; any format ffmpeg decodes. AIR sends `audio_22050_mono.wav` |

Query of `POST /v1/condense`, all optional:

| Parameter | Default | Meaning |
|---|---:|---|
| `block_seconds` | 8 | length of the compared sequences, 5 to 15. On a beat grid it is rounded to whole bars of four beats; the answer says what was used |
| `threshold` | 0.7 | similarity from which two sequences are a repeat, above 0 up to 1. Lower: more is merged, the result is shorter |
| `min_keep_seconds` | 30 | the kept parts are never shorter than this in total (or the whole track when it is shorter) |

When `CONDENSE_API_KEY` is set, `POST /v1/condense` needs `Authorization: Bearer <key>`.

Errors are `{"error": {"code": "...", "message": "..."}}`:

| Status | Code | When |
|---|---|---|
| 400 | `invalid_audio` | empty body |
| 400 | `bad_request` | an option is not a number or out of its range |
| 401 | `unauthorized` | bad or missing token |
| 413 | `invalid_audio` | upload larger than `MAX_UPLOAD_BYTES` |
| 415 | `bad_request` | not `application/octet-stream` |
| 422 | `invalid_audio` | ffmpeg cannot decode it, longer than `MAX_AUDIO_SECONDS` |
| 422 | `too_short` | less than 1 second |
| 429 | `busy` | no free slot within `QUEUE_TIMEOUT` (requests wait for a slot first) |
| 503 | `not_ready` / `model_unavailable` | warm-up not finished / failed |
| 504 | `timeout` | ffmpeg decoding or the analysis (`CONDENSE_TIMEOUT`) timed out |
| 500 | `internal` | anything else |

A track too short to compare (under two blocks, or not longer than `min_keep_seconds`), a silent one and one where nothing repeats are not errors: the answer is one segment that covers the whole track, `ratio` 1, with a warning.

### Answer

```json
{
  "engine": "condense", "version": "1.0.0", "elapsed_ms": 900,
  "duration": 213.333, "condensed_seconds": 109.452, "ratio": 0.5131,
  "tempo": 108.01, "block_seconds": 8.888, "threshold": 0.7,
  "segments": [
    {"start": 0.0, "end": 33.878, "group": 1, "rank": 4, "repeats": 1, "covers": 33.878},
    {"start": 33.878, "end": 42.766, "group": 2, "rank": 2, "repeats": 5, "covers": 39.426}
  ],
  "groups": [
    {"id": 2, "repeats": 5, "seconds": 39.426, "similarity": 0.7583,
     "members": [{"start": 33.878, "end": 42.766}, {"start": 42.766, "end": 52.21}]}
  ],
  "warnings": []
}
```

Times are seconds of the received audio, rounded to milliseconds. Unknown values are `null`.

| Key | Meaning |
|---|---|
| `duration`, `condensed_seconds`, `ratio` | length of the audio, total length of `segments`, their quotient |
| `tempo` | beats per minute of the grid the cuts are on; `null` when no beat was found (the cuts are then on a grid of 0.5 s, with a warning) |
| `block_seconds`, `threshold` | what was used |
| `segments` | the kept parts, ordered by `start`, never overlapping. Every cut is on a beat of the grid (or the start or end of the track) |
| `segments[].group`, `repeats` | the group of repeats the segment stands for and how many times that part sounds in the track; 1: a part that sounds once |
| `segments[].covers` | seconds of the track the segment stands for: its own length plus the dropped occurrences of its group. The `covers` of all segments add up to `duration` |
| `segments[].rank` | the order in which to keep segments under a duration limit: 1 stands for the most of the track (largest `covers`), ties go to the louder one. Unique, 1 to the number of segments |
| `groups` | every part of the track with all its occurrences (`members`, the kept one included), numbered in time order. The members of all groups tile the track: every second is in exactly one |
| `groups[].similarity` | mean similarity of the other occurrences to the kept one, 1 for a part that sounds once. Not a probability |

Two things the caller should know:

- **Segments that touch are one stretch of audio.** A segment is one part (one group), so a kept verse followed by a kept chorus are two segments with `end` of the first equal to `start` of the second. Join touching segments before cutting, so that no fade lands inside continuous audio. When only the first N by `rank` are kept, join what still touches.
- **One group can have more than one segment**: when a loop fills most of the track, or to reach `min_keep_seconds`, more occurrences of a group are kept. The first of them carries the dropped occurrences in `covers`, the others cover only themselves.

## How it works

The audio is decoded to 22050 Hz mono; STFT 2048/512. Everything below is deterministic.

1. **Beat grid.** The beats of `librosa.beat.beat_track`. When one constant tempo fits the onsets all along the track (the usual case of produced music), the even grid of that tempo is used instead: the tracker moves in whole frames and runs at its own pace through passages with weak onsets, which puts repeats of one part on different beats. The tempo is found by folding the onset peaks at every period within 6% of the tracked one and refined by a line fit. A tempo 4:3 or 3:2 away from it replaces it when the onsets on its grid are clearly stronger (the tracker sometimes counts three where the music counts four). No beats, no pulse or no attacks on the beats (ambient, speech): a fixed grid of 0.5 s, `tempo` null, a warning. More than 2000 beats: beats are merged in pairs.
2. **Features per beat**, four independent ones:
   - *harmony*: chroma (from the STFT), compressed, smoothed over the neighbouring beats, centred;
   - *timbre*: MFCC 1 to 12 of the mean dB mel spectrum of the beat (64 bands): the shape of the spectrum without its level;
   - *rhythm*: onset strength in three bands (below 250 Hz, 250 to 3000 Hz, above) in four steps per beat: where in the beat things are struck, and by what;
   - *energy*: level of the beat in dB.
3. **Sequences, not frames.** For every pair of blocks of `block_seconds` (any two start beats, at least a block apart) each feature gives a similarity in 0..1 over the whole block: mean chroma correlation, `exp(-(d/5 dB)²)` of the RMS spectral difference, the same with 3.5 dB for the level, correlation of the onset patterns. This is the diagonal mean of the beat-level similarity matrix, what `librosa.segment.recurrence_matrix` over `stack_memory` features compares, kept apart per feature. A single beat counts for at most 1.5 scales of distance, so one odd beat does not veto a block.
4. **One mismatch vetoes.** The similarity of two blocks is the **least** of the four, never a weighted sum: the same chords with another vocal or arrangement (timbre), a quiet and a full take of one chorus (energy), the same harmony over another groove (rhythm) are not repeats. Two beats repeat each other when some pair of blocks that holds both at the same place reaches `threshold`.
5. **Scan in time order.** A stretch that repeats an earlier *kept* stretch is dropped, so a dropped part always matches a kept one directly, not through a chain. Among the candidates the one with the most similarity above the threshold wins; a repeat that starts up to a quarter of a block later and fits clearly better is preferred (the part on the beat, not half a bar off). A loop is compared at lags of at least a block: its first block stays.
6. **No short pieces.** A dropped stretch under 6 s comes back, a kept one under 5 s grows, a deviation under 2.5 s inside a repeat (a fill, the last beat of the track) goes with the repeat.
7. **Groups.** The kept stretches are cut where a repeat starts or ends; each part with the dropped stretches that repeat it is a group.
8. **Which occurrence stays.** Any occurrence that repeats the whole part and is itself alike every other occurrence may replace the first one. The choice minimises the number of separate kept stretches (joins), then prefers the louder and the more typical occurrence.
9. **The least to keep.** A group keeps at least an eighth of what it stands for, and occurrences are added (next to kept ones first) until `min_keep_seconds` stay.
10. **Rank** by `covers`, then level.

The 0.7 of the default threshold corresponds to: chroma correlation 0.6, spectral shape 3 dB apart, level 2.1 dB apart, onset pattern correlation 0.6, each as a mean over the block. These scales were set on the six tracks of the Verification below, checked against the section labels of the allinone service; they are a calibration, not a measurement.

## Environment

| Variable | Default | Meaning |
|---|---:|---|
| `PORT` | 8080 | port of the container |
| `MAX_UPLOAD_BYTES` | 209715200 | largest upload |
| `MAX_AUDIO_SECONDS` | 1800 | longest decoded audio |
| `MAX_CONCURRENT` | 1 | analyses at once; the others wait |
| `QUEUE_TIMEOUT` | 120 | seconds a request waits for a slot before 429 |
| `FFMPEG_PATH`, `FFMPEG_TIMEOUT` | `ffmpeg`, 120 | decoder and its timeout, seconds |
| `CONDENSE_TIMEOUT` | 300 | seconds one request may take, decoding included; checked between the stages of the analysis, then 504 `timeout` |
| `CONDENSE_BLOCK_SECONDS`, `CONDENSE_THRESHOLD`, `CONDENSE_MIN_KEEP_SECONDS` | 8, 0.7, 30 | defaults of the options of a request |
| `CONDENSE_API_KEY` | | optional bearer token |
| `CONDENSE_URL` | `http://localhost:20012` | base url of the Go tool |

## Notes

- A cancelled request does not stop the Python computation: the slot is free when the analysis ends or its deadline passes.
- Keep the service on a private network: it decodes untrusted audio with ffmpeg (local files only, `-protocol_whitelist file,pipe`).
- Licences: librosa ISC, numba BSD-2, llvmlite BSD-2, numpy/scipy BSD-3, soundfile BSD-3 (libsndfile LGPL-2.1, dynamically linked), FastAPI MIT, uvicorn BSD-3; scikit-learn (BSD-3) and the other dependencies of librosa come with it. ffmpeg of Debian is a GPL build, used as a separate process. No model weights.

## Verification

Measured on macOS arm64 with the Docker image (`angelsyou/air-condense:dev`, linux/arm64, 1.07 GB) run with `--memory 2g --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true`, uid 10001, defaults of the options. Six tracks converted to 22050 Hz mono wav and sent with `cmd/condense`:

| Track | Seconds | Kept | Ratio | Segments | Stretches | Groups | Tempo | Answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ai generated | 194.8 | 129.8 | 0.67 | 8 | 4 | 8 | 150.0 | 0.8 s |
| female vocal | 213.3 | 109.5 | 0.51 | 6 | 3 | 6 | 108.0 | 0.7 s |
| male vocal + speech | 197.3 | 185.3 | 0.94 | 4 | 2 | 4 | 139.6 | 0.7 s |
| male vocal | 325.5 | 90.3 | 0.28 | 5 | 3 | 5 | 118.0 | 1.3 s |
| instrumental | 245.8 | 89.3 | 0.36 | 5 | 3 | 5 | 125.0 | 0.8 s |
| russian female vocal | 338.4 | 110.6 | 0.33 | 12 | 6 | 10 | 83.0 | 1.2 s |

A stretch is a run of touching segments, one piece of the cut audio.

What the cut loses was measured with the CLAP service of AIR (local container, 10 s windows, mean pooled): the cosine between the embedding of the whole track and the embedding of the condensed audio (48 kHz, cut with 15 ms fades), against the first N seconds of the track, N being the condensed length. "Weighted" pools the windows of the condensed audio with the `covers` of the segment each one falls in.

| Track | Condensed | First N seconds | Weighted | CLAP, whole | CLAP, condensed |
|---|---:|---:|---:|---:|---:|
| ai generated | 0.983 | 0.991 | 0.994 | 7.7 s | 4.8 s |
| female vocal | 0.985 | 0.992 | 0.990 | 7.4 s | 4.3 s |
| male vocal + speech | 1.000 | 0.998 | 1.000 | 7.3 s | 6.5 s |
| male vocal | 0.973 | 0.825 | 0.994 | 10.9 s | 3.7 s |
| instrumental | 0.998 | 0.974 | 0.996 | 8.0 s | 3.3 s |
| russian female vocal | 0.975 | 0.962 | 0.990 | 11.0 s | 4.1 s |
| mean | 0.986 | 0.957 | 0.994 | 8.7 s | 4.5 s |

- The condensed audio is closer to the whole track than its first N seconds on four tracks of six. On the two where it is not (a song whose first two minutes already hold every part) the difference is 0.007 and 0.008: a mean over windows also carries how often a part is played, and the cut removes exactly that. Pooling with `covers` puts it back.
- The speech heavy track keeps 94%: its verses share the chords, but their spectral shape and onset pattern differ from one to the next, and one feature is enough to veto. `threshold=0.6` keeps 84% of it and 23-48% of the others.
- The tempo agrees with the allinone service of AIR within 1 bpm on five tracks (150, 107, 118, 125, 83 there); on the sixth (139.6 here, 70 there) the grid is the double of the same pulse.
- Time and memory: 0.7-1.3 s per track; synthetic tracks of 10 and 30 minutes take 2.3 s and 7.8 s; the peak of the container over all of these was 0.76 GiB (cgroup `memory.peak`; `docker stats`, page cache included, showed up to 0.9 GiB). Ready 7-9 s after the start (numba compiles on every start).
- Error paths through the Go tool: random bytes -> 422 `invalid_audio`; the tests cover `too_short`, the limits, the key and the timeout.
- There is no ground truth for a cut list. The cut lists were read against the section labels of the allinone service; nobody listened to the cut audio. The numbers above say how close the condensed audio is for one embedding model, not that every cut is musical.
- Not verified: linux/amd64, `MAX_CONCURRENT` above 1, live recordings with a drifting tempo (they fall back to the tracked beats or to the fixed grid, where fewer repeats line up).

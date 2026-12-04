# clap

LAION CLAP as an HTTP service for AIR: one track in, out come

- the **track embedding**: 512 values, the L2 normalized mean of the L2 normalized window embeddings (`mean_pooling`);
- optionally the **embedding of every window** (`include_segments`);
- **zero-shot tags**: the labels of every dictionary sent with the request, ranked by the cosine similarity of the label prompt and the track;
- **cohesion**: how alike the windows of the track are.

No external calls at runtime, no training, nothing is stored: the upload is a spooled temp file deleted with the request.

## Model and licences

| | |
|---|---|
| Model | [`laion/larger_clap_music_and_speech`](https://huggingface.co/laion/larger_clap_music_and_speech), revision `195c3a3e68faebb3e2088b9a79e79b43ddbda76b` (pinned in the Dockerfile) |
| Weights licence | Apache-2.0 (model card metadata, checked 2026-12-03) |
| Code | Hugging Face `transformers` 4.55.4 CLAP port (Apache-2.0); upstream [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) is CC0-1.0 |
| Space | 512 dimensions, audio and text in the same space; 48 kHz mono, 10 second windows, non-fusion |

The Apache-2.0 licence covers the weights. It says nothing about the rights to the audio the model was trained on (music and speech sets of LAION, see the model card); an administrator decides whether that is acceptable for commercial use before `commercial_allowed` is set in `config/providers.json`.

**Do not use `laion/larger_clap_music`.** Its current revision on the Hub (`a0b4534a14f58e20944452dff00a22a06ce629d1`) holds untrained weights: every bias is zero, the batch norm statistics are at their initial values, every text gets the same vector and every track the same tags (checked 2026-12-03 by reading the tensors and by running tracks). The service refuses to start with such a checkpoint. The checkpoints of the same family that are trained and load with the same code: `laion/larger_clap_music_and_speech` (the default), `laion/larger_clap_general`; to change, rebuild with the `MODEL_ID` and `MODEL_REVISION` build args.

Vectors of different models or revisions are different spaces: never compare them. The answer always carries `model` and `revision`.

## API

| Method | Path | Body | Answer |
|---|---|---|---|
| GET | `/healthz` | | `{"status":"ok"}`; the route answers only after the model is loaded |
| GET | `/v1/info` | | model, revision, dimensions, device, cached prompts |
| POST | `/v1/analyze` | `multipart/form-data`: `audio` (file), `options` (JSON string) | embedding, windows, tags |
| POST | `/v1/embed/text` | `{"texts": ["..."]}` | one unit vector per text, same space as the audio |

`options` of `/v1/analyze`:

```json
{
  "segment_seconds": 10,
  "segment_overlap": 2,
  "include_segments": false,
  "top": 10,
  "dictionaries": {
    "genres": [{"label": "dream_pop", "prompt": "dream pop music"}],
    "moods": [{"label": "dreamy", "prompt": "dreamy music"}]
  }
}
```

- The whole track is cut into windows of `segment_seconds` every `segment_seconds - segment_overlap` seconds; the last window is moved back to end with the track. The model sees at most 10 seconds: a longer `segment_seconds` is capped (with a warning), a shorter window is repeat padded by the feature extractor. More than `CLAP_MAX_SEGMENTS` windows are replaced by that many evenly spaced ones (with a warning).
- `dictionaries` are the label lists of `prompts/*.json` of the repo. **The service owns no dictionary**: the caller sends them with every track, and the service embeds every prompt text once and keeps the vector in memory (`cached_prompts` in the answer). Only the first track after a start pays for the text encoder (about 4 s for the 266 labels of the repo on CPU).
- `Content-Length` is required (the Go client sets it).

Answer (vectors shortened):

```json
{
  "service_version": "2.0.0",
  "model": "laion/larger_clap_music_and_speech",
  "revision": "195c3a3e68faebb3e2088b9a79e79b43ddbda76b",
  "dimensions": 512,
  "device": "cpu",
  "sample_rate": 48000,
  "window_seconds": 10.0,
  "duration_seconds": 201.4,
  "segment_seconds": 10.0,
  "segment_overlap": 2.0,
  "segments_used": 25,
  "normalized": true,
  "aggregation": "mean_pooling",
  "embedding": [0.0123, -0.0456],
  "cohesion": {"mean": 0.93, "min": 0.81},
  "segments": [{"start": 0.0, "end": 10.0, "embedding": [0.01, -0.02]}],
  "score_type": "cosine_similarity",
  "tags": {"genres": [{"label": "pop", "score": 0.41, "support": 0.88}]},
  "cached_prompts": 266,
  "warnings": [],
  "elapsed_ms": 9000
}
```

### What the scores mean

- `score` is the **cosine similarity** (-1..1) of the label prompt and the pooled track vector. It is **not a probability and not calibrated**: it ranks the labels inside one dictionary. Scores of different dictionaries, and of differently worded prompts, are not comparable; there is no threshold that means "present".
- `support` is the share of the windows that have the label among their own top 3 of the dictionary: 1.0 means the whole track agrees, a low value means the label comes from a part of the track.
- `cohesion` is the cosine of every window to the track vector (mean and minimum). A low minimum says the track has a part that sounds unlike the rest.
- CLAP cannot tell the language, BPM, key, who sings or whether a track is AI generated. The `vocals` dictionary describes the sound of a voice; it says nothing about a performer.

### Errors

`{"error": {"code": "...", "message": "..."}}`

| Status | Code | When |
|---|---|---|
| 400 | `invalid_request` | no `audio` part |
| 401 | `unauthorized` | `CLAP_API_KEY` is set and the bearer token is wrong |
| 411 | `length_required` | no `Content-Length` |
| 413 | `too_large`, `too_long` | upload over `CLAP_MAX_UPLOAD_MB`, audio over `CLAP_MAX_AUDIO_SECONDS` |
| 422 | `invalid_audio`, `too_short`, `invalid_options`, `invalid_request` | ffmpeg cannot decode, under 1 second, bad options |
| 429 | `busy` | another track is being analyzed for longer than `CLAP_QUEUE_SECONDS` (`Retry-After: 10`) |
| 500 | `internal` | the model produced no valid vector |

One inference runs at a time; the other requests wait in line.

Audio is decoded by ffmpeg from the upload stream: WAV, FLAC, MP3, OGG/Opus work; MP4/M4A only with the index at the start (faststart). AIR always sends 48 kHz mono WAV.

## Run

```sh
cp .env.example .env
docker compose up --build -d
curl --fail http://127.0.0.1:8080/healthz
```

The build downloads the packages and the weights (about 780 MB) once; at runtime the container is offline (`HF_HUB_OFFLINE=1`), read only, non-root (uid 10001), with `/tmp` as tmpfs for the uploads.

Measured on 2026-12-04 (Apple Silicon, six real tracks of 3 to 5.5 minutes, 10 s windows with 2 s overlap, all six dictionaries):

| | Native macOS arm64 | Docker linux/arm64 (4 CPUs) |
|---|---|---|
| Seconds per track | 5 to 9 | 11 to 17.5 |
| First track after a start | + about 4 s (266 label prompts) | + about 4 s |
| Memory | about 1 to 1.6 GB RSS | 550 MB idle, 1.02 GB peak |
| Start to healthy | about 10 s | 13 s |

The image is 2.87 GB (linux/arm64). The container was run with the flags of `compose.yaml` (read only, tmpfs, all capabilities dropped, non-root) and once with `--network none`; its answers are equal to the native ones (same labels, scores within 0.0001). linux/amd64 uses the same Dockerfile and was not built.

GPU (NVIDIA container toolkit), in `.env`: `CLAP_DEVICE=cuda`, `CLAP_IMAGE_TAG=latest-gpu`, `TORCH_INDEX=https://download.pytorch.org/whl/cu126`, then `docker compose -f compose.yaml -f compose.gpu.yaml up --build -d`. The GPU image was not tested.

Without Docker (how the service was verified, macOS arm64, Python 3.11):

```sh
python3.11 -m venv venv && venv/bin/pip install torch==2.7.1 -r requirements.txt
venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("laion/larger_clap_music_and_speech", revision="195c3a3e68faebb3e2088b9a79e79b43ddbda76b", local_dir="model", allow_patterns=["*.json","*.txt","pytorch_model.bin"])'
CLAP_MODEL_DIR=model HF_HUB_OFFLINE=1 venv/bin/uvicorn app:app --host 127.0.0.1 --port 8080
```

## Configuration

| Variable | Default | |
|---|---|---|
| `CLAP_DEVICE` | `cpu` | `cpu` or `cuda` |
| `CLAP_THREADS` | `4` | torch CPU threads |
| `CLAP_BATCH_SIZE` | `4` | windows per forward pass |
| `CLAP_MAX_UPLOAD_MB` | `400` | upload limit; 30 minutes of 48 kHz mono 16 bit WAV are 165 MB |
| `CLAP_MAX_AUDIO_SECONDS` | `1800` | longer audio is rejected, never cut silently |
| `CLAP_MAX_SEGMENTS` | `256` | windows per track |
| `CLAP_MAX_LABELS` | `2000` | labels of all dictionaries of one request |
| `CLAP_QUEUE_SECONDS` | `120` | how long a request waits for the model before `429` |
| `CLAP_API_KEY` | | optional bearer token of `/v1/*` |
| `CLAP_MODEL_DIR` | `/opt/clap-model` | folder of the weights (set by the image) |
| `CLAP_MODEL_ID`, `CLAP_MODEL_REVISION` | set by the image | what the answer reports; they are build args (`MODEL_ID`, `MODEL_REVISION`), never set them apart from the weights |

## Go client

`services/clap/client` (package `clap`, standard library only):

```go
c, err := clap.New("http://air-clap:8080", "", nil)
dicts, missing := clap.LoadDictionaries("prompts", "genres", "moods", "instruments", "vocals", "activities", "eras")
overlap := 2.0
r, err := c.AnalyzeFile(ctx, "/tmp/job/prepared/audio_48000_mono.wav", clap.Options{
    SegmentSeconds: 10, SegmentOverlap: &overlap, IncludeSegments: false, Dictionaries: dicts,
})
// r.Embedding []float32, r.Tags["genres"][0].Label, r.Cohesion
```

Errors of the service are `*clap.Error` (`Status`, `Code`, `Message`). The client checks the length of every vector and that it has no NaN or Inf.

Command line:

```sh
CLAP_URL=http://127.0.0.1:8080 go run ./services/clap/cmd/clap -prompts prompts -segments -o answer.json song.wav
```

## AIR adapter

`internal/providers/local/clap.go`, provider `clap`. It uploads the 48 kHz mono WAV of the job, sends the dictionaries of `PROMPTS_DIR` and maps the answer:

- `Data`: `genres`, `moods`, `instruments`, `vocals`, `activities`, `eras` (`[{label, score, support}]`, best first), `score_type` = `cosine_similarity`, `score_note`;
- `Features`: `segments`, `segment_seconds`, `segment_overlap`, `segment_cohesion_mean`, `segment_cohesion_min`;
- `Embeddings`: one `audio` vector (`mean_pooling`, normalized, model and revision), plus one `audio_segments` vector per window when `CLAP_RETURN_SEGMENTS=true` and the job wants audio embeddings.

| Key | Default | |
|---|---|---|
| `CLAP_ENABLED` | `false` | |
| `CLAP_URL` | `http://air-clap:8080` | |
| `CLAP_API_KEY` | | |
| `CLAP_MODEL` | | expected model of the service; a different one is a warning |
| `CLAP_CHECKPOINT` | | expected revision of the service; a different one is a warning |
| `CLAP_SEGMENT_SECONDS` | `10` | |
| `CLAP_SEGMENT_OVERLAP` | `2` | |
| `CLAP_RETURN_SEGMENTS` | `false` | |
| `CLAP_PROMPTS_DIR` | `PROMPTS_DIR` | folder of the dictionaries |
| `CLAP_TOP` | `10` | labels kept per dictionary |
| `CLAP_TIMEOUT` | `300s` | |

## Tests

```sh
venv/bin/pytest services/clap/tests                # windows, pooling, ranking: no model
go test ./services/clap/... ./internal/providers/local/ -run 'CLAP|Analyze|EmbedText|Error|New|Valid|LoadDictionaries'
```

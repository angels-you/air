# mert — music embeddings of AIR

HTTP service around [m-a-p/MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M): one 768-dimensional embedding of a whole track and, on request, one per segment. AIR calls it through `internal/providers/local/mert.go` with the Go client in `client/`.

The service does one thing: audio in, vectors out. It trains nothing, stores nothing and has no labels: MERT embeddings are not a genre, mood or AI-music classifier.

## Licence — read first

| Part | Licence |
|---|---|
| Code of this service | the licence of the AIR repository |
| MERT code (`modeling_MERT.py`, `configuration_MERT.py` in the model repository; github.com/yizhilll/MERT) | Apache-2.0 for the GitHub code; the files in the Hugging Face repository carry no separate notice |
| **MERT-v1-95M weights** | **CC BY-NC 4.0 — non-commercial only** |

The weights may not be used in a commercial product without a separate agreement with the authors. Music Angels is a commercial service, so in `COMMERCIAL_MODE=true` this provider must stay disabled (`MERT_ENABLED=false`, and the provider policy in `config/providers.json` not approved) until that agreement exists. The vectors are derived from the weights: keep them out of commercial features too. The image built from this folder contains the weights and falls under the same restriction — do not publish it to a public registry as a commercially usable image.

## What it returns

`POST /v1/embed` with the audio file as the request body:

```json
{
  "service_version": "2.0.0",
  "model": "m-a-p/MERT-v1-95M",
  "revision": "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5",
  "device": "cpu",
  "sample_rate": 24000,
  "duration": 331.52,
  "layer": "mean",
  "layers": 13,
  "dimensions": 768,
  "window_seconds": 5.0,
  "windows": 66,
  "windows_silent": 0,
  "frames": 24856,
  "normalized": true,
  "pooling": "time_mean,layer_mean,window_frame_weighted_mean",
  "norm": 1.9,
  "embedding": [0.0123, "... 768 values"],
  "window_similarity": {
    "score_type": "cosine_similarity",
    "to_track_mean": 0.97, "to_track_min": 0.9, "to_track_std": 0.01,
    "adjacent_mean": 0.97, "adjacent_min": 0.9
  },
  "segments": [],
  "elapsed_ms": 20000
}
```

(the numbers above show the shape; measured values are in "Verified" below)

How the track vector is made, exactly:

1. ffmpeg decodes the upload to mono 24 kHz float PCM (the rate the model was trained on).
2. The PCM is cut into consecutive windows of `window_seconds` (5 s, the crop length of MERT training). No overlap. A tail shorter than 1 s joins the last window. Every window is normalized to zero mean and unit variance by the feature extractor of the model, as in training.
3. Windows with an RMS under `MERT_SILENCE_DBFS` (-60 dBFS) are left out and counted in `windows_silent`: the per-window normalization would blow digital silence up to full-scale noise and bend the track vector (measured: the silent tail of a test track had a cosine of 0.32 to its own track). A file with nothing but silence is refused (`silent`).
4. The other windows go through the model in batches of `MERT_BATCH` (4): memory does not grow with the length of the track. A 5.5 minute track is 66 forward windows, never one tensor.
5. For every window the 13 hidden states (the transformer input and the 12 layers, 75 frames per second) are mean pooled over time.
6. Layer choice `layer`:
   - `mean` (default) — the plain mean of the 13 time-pooled hidden states. MERT layers hold different information (lower layers are closer to timbre and pitch, upper ones to tags), and the model card advises to use all of them; without a trained probe the unweighted mean is the neutral choice.
   - `last`, or an index `0`..`12` — that hidden state alone (`0` is the transformer input).
7. The window vectors are averaged with the number of frames as the weight (all windows weigh the same except a shorter or longer last one).
8. The result is L2 normalized (`normalize=false` returns it raw). `norm` is the length before normalization.

A vector only compares with vectors made with the same model, revision, layer and window. The AIR adapter writes all of it into the embedding version: `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5;layer=mean;window=5s`.

`window_similarity` says how alike the windows of the track are: the cosine of every window vector to the track vector, and of neighbouring windows. MERT vectors share a large common component, so all cosines are close to 1; the values are useful only next to other MERT values and are not probabilities.

Segments (`segments=true`, off by default): consecutive windows are pooled the same way into segments of `segment_seconds` (30 s). The number of segments is bounded by `MERT_MAX_SEGMENTS` (64): a longer track gets longer segments, never more of them. Each segment has `start`, `end` (seconds), `windows`, `frames`, `similarity_to_track` and its `embedding`; a segment of silence has no vector and is not listed.

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | liveness |
| GET | `/readyz` | readiness: the model is loaded and ran a forward pass |
| GET | `/v1/info` | model, revision, dimensions, limits, licence of the weights |
| POST | `/v1/embed` | audio bytes in the body → JSON |

Query of `/v1/embed`: `layer` (`mean`), `window_seconds` (5, 1..30), `segments` (`false`), `segment_seconds` (30, 1..600), `normalize` (`true`).

With `MERT_API_KEY` set, `/v1/info` and `/v1/embed` need `Authorization: Bearer <key>`.

Errors are `{"error": {"code": "...", "message": "..."}}`:

| Status | Code | When |
|---|---|---|
| 400 | `invalid_audio` | empty body |
| 401 | `unauthorized` | wrong key |
| 413 | `too_large` | body over `MERT_MAX_UPLOAD_MB` |
| 422 | `invalid_audio` | not decodable, or longer than `MERT_MAX_SECONDS` |
| 422 | `too_short` | under 1 second |
| 422 | `silent` | every window is silence |
| 422 | `invalid_request` | bad query |
| 429 | `busy` | one inference runs and `MERT_MAX_QUEUE` requests already wait (`Retry-After: 5`) |
| 500 | `internal` | inference failed |
| 503 | `not_ready` | model not loaded |

One inference runs at a time; up to `MERT_MAX_QUEUE` more requests wait for it.

## Run

```sh
cp .env.example .env
docker compose up --build -d      # CPU, linux/amd64 or linux/arm64
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d   # NVIDIA, linux/amd64
```

The build needs the internet once: Python packages and 378 MB of weights from Hugging Face, baked into the image at `/opt/model`. At runtime the container is offline (`HF_HUB_OFFLINE=1`), read-only, non-root (uid 10001), with a tmpfs `/tmp` for the upload of the running request and for the copy of the model code transformers makes before importing it (`HF_MODULES_CACHE=/tmp/hf-modules`).

Without Docker (how the service was verified):

```sh
python3.11 -m venv venv && venv/bin/pip install torch==2.6.0 -r requirements.txt
venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("m-a-p/MERT-v1-95M", revision="12af15fef9d0ac838c3f475bfbbf26d2060dd4f5", local_dir="model", allow_patterns=["config.json","preprocessor_config.json","configuration_MERT.py","modeling_MERT.py","pytorch_model.bin"])'
MERT_MODEL_DIR=$PWD/model venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8080
```

## trust_remote_code

MERT is not a class of transformers: `AutoModel.from_pretrained(..., trust_remote_code=True)` imports `modeling_MERT.py` and `configuration_MERT.py` from the model repository, i.e. runs their Python. What protects against a changed repository:

- The image pins the **full commit** `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5` (the short `12af15f` resolves to it; it is the head of `main`, last modified 2025-05-25).
- The files are downloaded at build time only and loaded with `local_files_only=True`.
- At start the service compares the sha256 of the two Python files and of the weights with the reviewed ones (in `app/main.py`, `REVIEWED`) and refuses to start on a mismatch. Another model or revision needs `MERT_TRUST_UNREVIEWED=true`, after you read its code.

| File | sha256 |
|---|---|
| `configuration_MERT.py` | `ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03` |
| `modeling_MERT.py` | `6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c` |
| `pytorch_model.bin` | `a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd` |

What the reviewed code does: `configuration_MERT.py` is a `PretrainedConfig` subclass with fields only. `modeling_MERT.py` defines `MERTModel`, a `HubertModel` subclass with its own feature projection and optional CQT / deepnorm variants that MERT-v1-95M does not use (`feature_extractor_cqt=false`, `deepnorm=false`). It imports `torch`, `transformers` and, optionally, `nnAudio` (not installed, not needed: the import failure prints one warning line at start). No network, file, subprocess, `eval` or `exec` calls. The weights are a pickle (`pytorch_model.bin`, the repository has no safetensors); transformers loads it with `torch.load(weights_only=True)`.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `MERT_MODEL` | `m-a-p/MERT-v1-95M` | build time: model repository |
| `MERT_REVISION` | `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5` | build time: full commit |
| `MERT_MODEL_DIR` | `/opt/model` | folder of the snapshot |
| `MERT_DEVICE` | `cpu` | `cpu`, `cuda`, `mps` or `auto` (cuda when present) |
| `MERT_THREADS` | `4` | torch CPU threads |
| `MERT_BATCH` | `4` | windows per forward pass |
| `MERT_WINDOW_SECONDS` | `5` | default window |
| `MERT_MAX_SEGMENTS` | `64` | most segment vectors of one answer |
| `MERT_SILENCE_DBFS` | `-60` | windows with a lower RMS are left out of the vector |
| `MERT_MAX_QUEUE` | `2` | requests that may wait for the running one |
| `MERT_MAX_SECONDS` | `1800` | longer audio is refused |
| `MERT_MAX_UPLOAD_MB` | `200` | body limit (30 minutes of 24 kHz mono 16-bit wav is 86 MB) |
| `MERT_DECODE_TIMEOUT` | `120` | ffmpeg timeout, seconds |
| `MERT_TRUST_UNREVIEWED` | `false` | load a model whose code is not in `REVIEWED` |
| `MERT_API_KEY` | empty | bearer token |

AIR side (`MERT_*` of the reporter): `MERT_ENABLED` (false), `MERT_URL` (`http://air-mert:8080`), `MERT_API_KEY`, `MERT_MODEL`, `MERT_TIMEOUT`, and the keys of `MERTConfig`: `MERT_REVISION` (warn when the service runs another commit), `MERT_LAYER` (`mean`), `MERT_WINDOW_SECONDS` (service default), `MERT_RETURN_SEGMENTS` (false), `MERT_SEGMENT_SECONDS` (service default 30).

## Go client

```go
import mert "github.com/angels-you/air/services/mert/client"

c, _ := mert.New("http://air-mert:8080", "", nil)
r, err := c.EmbedFile(ctx, "audio_24000_mono.wav", mert.Options{Segments: true})
// r.Embedding: 768 float32, unit length; r.Revision, r.Layer, r.WindowSeconds name the space
```

`go run ./services/mert/cmd/mert -url http://127.0.0.1:8080 track.wav` prints the answer; `-info` the service info; `-cosine a.wav b.wav` the cosine similarity of two files.

## Tests

```sh
go test ./services/mert/... ./internal/providers/local/ -run 'MERT|Embed|Layer|Invalid|Error|New|Cosine'
MERT_MODEL_DIR=/path/to/model python -m pytest services/mert/tests   # test_service.py is skipped without the snapshot
MERT_URL=http://127.0.0.1:8080 services/mert/tests/smoke.sh        # against a running service
```

Test audio is synthetic (ffmpeg sine waves); no music is stored in the repository.

## Verified

Run natively on macOS arm64 (Apple Silicon, CPU, 4 torch threads), Python 3.11, torch 2.6.0, transformers 4.40.2, through the Go client (`cmd/mert`) on six private test tracks converted to 24 kHz mono wav. The Docker image is covered below.

| Track | Seconds | Windows (silent) | Segments | Cohesion mean / min | Time, s |
|---|---:|---:|---:|---|---:|
| female vocal | 213.3 | 43 (0) | 8 | 0.968 / 0.934 | 15.0 |
| male vocal | 325.5 | 65 (0) | 11 | 0.969 / 0.873 | 22 |
| male vocal + speech | 197.3 | 39 (1) | 7 | 0.960 / 0.816 | 14.0 |
| Russian female vocal | 338.4 | 67 (1) | 12 | 0.954 / 0.836 | 25.2 |
| instrumental | 245.8 | 49 (0) | 9 | 0.948 / 0.935 | 14.2 |
| AI generated | 194.8 | 39 (0) | 7 | 0.925 / 0.813 | 12.4 |

- All vectors: 768 values, finite, unit length. About 13–15× faster than real time; peak RSS of the service 1.23 GB.
- The same track sent twice gives bit-identical track and segment vectors.
- Cosine between the two halves of one track: 0.974–0.989 (mean 0.982). Between different tracks: 0.766–0.930 (mean 0.864). Between a half of one track and the other half of another: at most 0.923. Every first half is closest to its own second half. Six tracks are a sanity check, not a benchmark.
- The cosines are compressed into a narrow band near 1 (MERT vectors share a large common component). Ranking works; absolute thresholds must be learned on the real catalogue, and subtracting the catalogue mean before comparing is worth testing there.
- `layer=last` gives a different space (cosine 0.61 to the `mean` vector of the same track): never mix layers.
- transformers prints at start that `encoder.pos_conv_embed.conv.parametrizations.weight.original0/1` are "newly initialized". That message is wrong for this checkpoint: torch converts the old `weight_g`/`weight_v` layout on load. The service checks at start that both tensors equal the checkpoint and that nothing else is missing, and refuses to start otherwise.

Docker (image `angelsyou/air-mert:dev`, linux/arm64, 1.64 GB, built in about 3 minutes with a warm base layer; Docker Desktop with 6 CPUs, `MERT_THREADS=4`):

- Run with the flags of `compose.yaml`: `--read-only --tmpfs /tmp:size=1g --cap-drop ALL --security-opt no-new-privileges:true --init --memory 4g`, uid 10001. The healthcheck went `healthy` 13–21 s after start; `/srv` is read-only, the model code is copied to `/tmp/hf-modules`.
- Three tracks (female vocal, Russian female vocal, instrumental) through the Go client: the same windows, silent windows, frames and segments as natively; track and segment vectors differ from the native ones by at most 6e-7 per value (cosine 1.000000000) — float noise between the macOS and Linux builds of torch.
- 29 s, 54 s and 39 s per track (213 s, 338 s and 246 s of audio): about twice slower than natively on the same machine, with other containers running next to it. Memory: 0.94–1.0 GB idle, 1.68 GB peak.
- With `--network none` the container starts, goes healthy and returns the same vector (equal as float32) as with a network: nothing is downloaded at runtime.
- The same track twice in the container: identical vectors.

Not verified: linux/amd64 (not built), CUDA (`compose.gpu.yaml`), `MERT_DEVICE=mps`, `docker compose up` itself (the container was started with `docker run` and the same flags), MERT-v1-330M, tracks longer than 5.6 minutes, concurrent requests against the queue.

## Privacy

The upload lives in a per-request temporary folder and is deleted when the request ends; nothing is logged about its content; no access log. The model runs in inference mode: no training, no fine-tuning, no data leaves the container. The container needs no outbound network at runtime — deny it in the deployment (`internal: true` network), offline flags are not a firewall.

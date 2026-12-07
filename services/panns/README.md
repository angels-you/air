# PANNs HTTP service + Go client

AudioSet tagging and audio embeddings for AIR. The service runs the original PANNs Cnn14 32 kHz AudioSet checkpoint (`Cnn14_mAP=0.431.pth`, 527 classes, 2048-dimensional embedding) through the model code of `panns-inference`. No training, no third-party inference API, nothing kept of a track. Only the Docker build downloads dependencies, the class labels and the weights; at runtime the service needs no internet access.

## Quick start

Requires Docker Engine and Compose v2 and internet access for the build. The image is meant for linux/amd64 and linux/arm64 (all pinned packages have wheels for both); it has been built and run on linux/arm64 only, see "Testing and limitations".

```sh
docker compose up --build -d
docker compose logs -f panns
curl -fsS http://localhost:8096/readyz
curl -fsS http://localhost:8096/v1/model
```

The checkpoint (327 428 481 bytes) is fetched once at image build from Zenodo record 3987831 and checked against the MD5 Zenodo publishes for it (`541141fa2ee191a88f24a3219fff024e`) and its SHA-256; the AudioSet label map (`class_labels_indices.csv`) is checked against its SHA-256 and for 527 rows in index order. Both end up in `/home/panns/panns_data`, where `panns-inference` looks for them, so the package never tries to download anything when it is imported. Zenodo throttles a connection and may close a transfer halfway: the build resumes it (`curl -C - --retry`).

The first seconds of every start go to importing `librosa`/`matplotlib` (pulled in by `panns-inference`; matplotlib builds its font cache in `/tmp`) and loading the checkpoint; `/readyz` answers only when the model is loaded.

The service listens on port 8080 in the container; Compose exposes 8096 only on localhost. Other services on the same network use `http://panns:8080` (AIR: `PANNS_URL`). Keep it on a private network; set `PANNS_API_KEY` in a private env file if it is reachable by anything but AIR. This Compose file does not enforce egress filtering by itself.

### NVIDIA GPU (optional)

Requires compatible NVIDIA driver, NVIDIA Container Toolkit and Compose v2.30+ (for `gpus: all`).

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
```

This builds a separate CUDA 12.6 PyTorch image. `PANNS_DEVICE=cuda` fails startup if no CUDA is visible, rather than silently falling back. `auto` detects available CUDA. CPU is the default. GPU execution is not required.

## API

| Method | Path | Description |
|---|---|---|
| GET | /healthz | Liveness |
| GET | /readyz | Model loaded: `{"status":"ready","model":..,"version":..}` |
| GET | /v1/model | Model, checkpoint version, package versions, device and limits |
| POST | /v1/analyze | Raw audio stream |

`POST /v1/analyze` consumes raw file bytes (NOT multipart/form-data) with `Content-Type: application/octet-stream`. FFmpeg decodes the first audio stream to mono float32 at 32 kHz (AIR sends a 32 kHz mono WAV, so nothing is resampled twice).

```sh
curl --fail-with-body -X POST \
  'http://localhost:8096/v1/analyze?top_k=20&embedding=true&segments=false' \
  -H 'Content-Type: application/octet-stream' \
  --data-binary @song.wav > result.json
```

If an API key is set, also send `Authorization: Bearer YOUR_KEY`.

| Query parameter | Default | Description |
|---|---|---|
| top_k | 20 | 1–527 classes in `tags` |
| embedding | true | Return the embedding vector |
| segments | false | Return the top classes of every window |
| segment_top_k | 5 | 1–527 classes per window in `segments` |

Answer (vector and most classes cut):

```json
{
  "model": "Cnn14_mAP=0.431",
  "version": "0123456789ab",
  "packages": {"panns_inference": "0.1.1", "torch": "2.7.1"},
  "device": "cpu",
  "sample_rate": 32000,
  "duration": 183.2,
  "window_seconds": 10,
  "window_count": 19,
  "aggregation": "duration_weighted_mean",
  "score_type": "sigmoid",
  "tags": [{"index": 137, "id": "/m/04rlf", "label": "Music", "score": 0.81, "max": 0.93}],
  "classes": {"ids": ["/m/09x0r"], "labels": ["Speech"], "mean": [0.02], "max": [0.31]},
  "timeline": {"starts": [0, 10], "ends": [10, 20], "scores": {"Speech": [0.01, 0.02], "Singing": [0.0, 0.4], "Music": [0.9, 0.8]}},
  "embedding_dim": 2048,
  "embedding": []
}
```

- `version` is the first 12 hex digits of the SHA-256 of the checkpoint file.
- `classes` always holds all 527 AudioSet classes in index order as columns: `mean` is the mean of the class score over the windows weighted by window length, `max` the highest window. `tags` are the `top_k` classes by mean (`score` = mean).
- `timeline` is the score of Speech, Singing and Music in every window.
- `embedding` is the 2048-d output of the Cnn14 `fc1` layer, mean pooled over the windows (weighted by length), not normalized.
- All scores are the independent per-class sigmoid outputs of Cnn14: multi-label, not a distribution and not calibrated probabilities. Labels such as "Male singing" or "Female speech, woman speaking" are AudioSet class names describing how the audio sounds to the model; they say nothing about who performs.
- The track is cut into non-overlapping `PANNS_WINDOW_SECONDS` windows (10 s, the clip length Cnn14 was trained on); a last window shorter than one second is zero padded to one second. This aggregation is the policy of this service, not an official PANNs track-level algorithm. `segments` are clip-level tags, not frame-wise event boundaries. Keep the window length and model constant when comparing vectors.

Errors are `{"detail": "..."}`: 400 empty input, 401 invalid API key, 408 upload timeout, 413 upload too large, 415 unsupported content type, 422 audio cannot be decoded or is too long, or bad query parameters, 429 busy (one job at a time, waits `PANNS_QUEUE_TIMEOUT`), 500 unexpected model error. The upload is streamed to a temporary directory and removed after processing; nothing is kept. If a client disconnects during inference, the current job still runs to its end.

## Go client (standard library only)

```go
import panns "github.com/angels-you/air/services/panns/client"

c := panns.New("http://127.0.0.1:8096")
// c.APIKey = os.Getenv("PANNS_API_KEY")
result, err := c.AnalyzeFile(ctx, "song.wav", panns.Options{TopK: 30})
// result.Classes, result.Tags, result.Timeline, result.Embedding
```

`Analyze(ctx, reader, size, options)` takes any `io.Reader` (size `-1` for unknown length). A non 2xx answer is a `*panns.HTTPError` with `StatusCode` and `Detail`. The client does not retry. `Client.HTTP` may be replaced; its default timeout is 15 minutes.

```sh
go run ./services/panns/cmd/panns -url http://127.0.0.1:8096 -file song.wav -top 30 > result.json
go test ./services/panns/...
```

AIR uses the client in `internal/providers/local/panns.go`, which sorts the classes into instruments, genres, moods, vocals and other tags by an explicit table of AudioSet labels.

## Configuration

Defaults in `.env.example`:

| Variable | Default | Purpose |
|---|---:|---|
| PANNS_DEVICE | cpu | cpu / cuda / auto |
| PANNS_THREADS | 4 | PyTorch CPU threads |
| PANNS_MAX_UPLOAD_MB | 256 | MiB, maximum 1024 (30 min of 32 kHz mono WAV is 110 MiB) |
| PANNS_MAX_AUDIO_SECONDS | 1800 | Maximum 7200 seconds |
| PANNS_WINDOW_SECONDS | 10 | 1–30 seconds; affects vector compatibility |
| PANNS_DECODE_TIMEOUT | 120 | FFmpeg timeout seconds |
| PANNS_QUEUE_TIMEOUT | 120 | Wait for inference slot, seconds |
| PANNS_UPLOAD_TIMEOUT | 60 | Upload timeout seconds |
| PANNS_API_KEY | empty | Optional bearer token |

One model instance and one active job per container; scale by replicas. Measured natively on an Apple Silicon Mac (CPU, 4 threads, torch 2.7.1): 3.4–5.9 s for tracks of 195–338 s (about 1/60 of real time), 0.5 GB resident after loading, about 1.0 GB at peak. In the linux/arm64 container (4 CPUs): 4.7–8.0 s per track, 0.75 GiB after loading, 1.1 GiB at peak. Not measured with CUDA. Compose limits the container to 4 CPUs and 4 GiB (6 GiB for GPU); `/tmp` is a 512 MiB tmpfs that holds the upload while it is analysed. No model training or fine-tuning is implemented.

## What the model is good for

Cnn14 was trained on AudioSet (YouTube clips, 527 general sound classes). For music it gives useful signals for singing / speech / rapping, broad instrument families, broad genres and non-musical sounds (applause, crowd, noise). It is not a fine genre classifier, not a language detector, not an AI-music detector, and its "Male singing" / "Female singing" classes describe the sound only. AIR combines it with music-specific models. The 2048-d vector is a general audio embedding: compare it only with vectors of the same checkpoint and window length (pgvector: `halfvec(2048)` with cosine distance, as plain `vector` indexes stop at 2000 dimensions).

## Testing and limitations

- `go test ./services/panns/...` — the client against an HTTP mock; `go test ./internal/providers/local/ -run PANNs` — the AIR adapter against a real answer of the service.
- `python -m pytest tests` — windowing and ranking helpers.
- Verified natively on macOS arm64 (Python 3.11, the pinned requirements): checkpoint MD5/SHA-256, model load with `weights_only=True`, six real tracks through the Go cmd tool and the AIR adapter, an instrumental track gets no vocal classes while sung and spoken tracks do, error answers (400, 415, 422).
- Cnn14 scores of music are small for everything but "Music" (a sung track has "Singing" near 0.05–0.1 per window, an instrumental near 0.01); a quiet or short vocal part can stay below the reporting limits of the adapter, which are heuristics set on a handful of tracks.
- Verified in Docker (linux/arm64, image 2.04 GB, built in about 8 minutes): the build with its checksum checks, start as uid 10001 with a read-only root, `/tmp` tmpfs, all capabilities dropped and `--memory 3g`; ready about 20 s after start and the healthcheck goes healthy; six tracks in 4.7–8.0 s each (4 CPUs) with at most 1.1 GiB in use; answers equal to the native ones (class scores within 0.00001, embedding within 1e-6); one run with `--network none`.
- NOT verified: linux/amd64, CUDA (`compose.gpu.yaml`), `docker compose up` itself (the image was run with the same flags by `docker run`).

## Upstream licenses and references

- Model code: `panns-inference` 0.1.1 (https://github.com/qiuqiangkong/panns_inference, PyPI) — MIT. Original training code: https://github.com/qiuqiangkong/audioset_tagging_cnn — MIT.
- Weights: Zenodo record 3987831 (https://doi.org/10.5281/zenodo.3987831) — CC BY 4.0 as stated by the record: commercial use allowed with attribution. Attribution: Qiuqiang Kong, Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang, Mark D. Plumbley, *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition (Pretrained Models)*. The checkpoint is used unchanged.
- The weights were trained on AudioSet: its segment lists and labels are CC BY 4.0, the audio itself is YouTube video sound that Google does not license. Whether that matters for commercial use of the weights is a legal question the CC BY licence of the weights does not answer; an administrator has to accept it before `PANNS_ENABLED=true`.
- Class names: `class_labels_indices.csv` is part of the AudioSet dataset release (CC BY 4.0, Google). The grouping of the classes into instruments / genres / moods / vocals in the AIR adapter follows the AudioSet ontology (https://github.com/audioset/ontology), which is CC BY-SA 4.0: attribute it, and treat that table as share-alike material.
- PyTorch (BSD-3), torchlibrosa (MIT), librosa (ISC), FFmpeg (the Debian build is GPL) have their own terms; review them before distributing the image.

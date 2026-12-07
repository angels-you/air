# muq service

MuQ and MuQ-MuLan ([tencent-ailab/MuQ](https://github.com/tencent-ailab/MuQ), PyPI `muq==0.1.0`) as one
local HTTP service for AIR. One request per track returns three things that never mix:

| Part | Model | What | Space |
|---|---|---|---|
| `muq` | `OpenMuQ/MuQ-large-msd-iter` | mean of the hidden states of one layer over all frames of the track, L2 normalized | 1024-d, music only |
| `mulan` | `OpenMuQ/MuQ-MuLan-large` | mean of the unit audio latents of the 10 s clips of the track, L2 normalized | 512-d, joint music-text |
| `tags` | `OpenMuQ/MuQ-MuLan-large` | cosine similarity of the `mulan` vector and the text of every label the caller sends | scores, not probabilities |

`muq` and `mulan` are **different vector spaces**: they are separate embedding entries with their own
model and version and must never be compared or averaged with each other (or with CLAP, MERT, ...).

## Licence: read before enabling

- Code of `muq`: MIT.
- **Weights of both models: CC BY-NC 4.0** (`LICENSE_weights` of the package and the `license: cc-by-nc-4.0`
  field of both model cards, checked 2026-12-03). Non-commercial only. AIR does not check this: keep
  `MUQ_ENABLED=false` in a commercial service unless Tencent grants a separate licence. The embeddings and tags are derived
  from the weights; this wrapper grants no rights to them.
- Text tower base `FacebookAI/xlm-roberta-base`: MIT.
- The open MuQ was trained on the Million Song Dataset; its authors say it may not reach the numbers of the paper.

Nothing is trained or fine-tuned here and no audio leaves the container.

## Weights

Pinned by commit and sha256 in `app/weights.py`; `python -m app.download` writes them as plain folders into
`MUQ_MODELS_DIR` (default `/models/muq`, 5.1 GB) and verifies the checksums:

| Folder | Repository | Revision | Size |
|---|---|---|---|
| `muq-large-msd-iter` | `OpenMuQ/MuQ-large-msd-iter` | `0562a57814f6f8bbd9fdea0a25921a2fce1a841a` | 1.33 GB |
| `muq-mulan-large` | `OpenMuQ/MuQ-MuLan-large` | `2e01c796b71dca71b45251384c04cd7b237c9020` | 2.65 GB |
| `xlm-roberta-base` | `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` | 1.13 GB |

The server never downloads (`HF_HUB_OFFLINE=1`): upstream `MuQMuLan.from_pretrained` would fetch its two base
towers from the hub by name at whatever `main` is, so the service builds the model from the local folders and
loads the checkpoint itself. `MUQ_MODELS=mulan` still needs the `muq-large-msd-iter` folder (the audio tower is
built from it, then overwritten by the MuQ-MuLan checkpoint).

## Start

```sh
cp .env.example .env
docker compose run --rm weights     # once: 5.1 GB into the volume, needs the internet
docker compose up -d --build muq    # offline from here on
curl http://127.0.0.1:8090/readyz
```

`docker build --build-arg BAKE_WEIGHTS=1 .` puts the weights into the image instead (image about 7 GB).
Natively: a Python 3.11 venv with `torch==2.6.0 torchaudio==2.6.0` and `requirements.txt`, ffmpeg in PATH,
`MUQ_MODELS_DIR=... python -m app.download`, then `uvicorn app.main:app --port 8090 --workers 1`.

## API

| Method | Path | |
|---|---|---|
| GET | `/healthz` | the process is up |
| GET | `/readyz` | 200 with models, revisions and device once the models are in memory, else 503 `not_ready` |
| POST | `/v1/analyze` | multipart: `file`, `labels` (json, optional), `segments` (bool), `top_k` (int, 0 = all) |
| POST | `/v1/text` | json `{"texts": [...]}`: MuQ-MuLan text vectors (text to music search in the `mulan` space) |

Errors are `{"code": "...", "message": "..."}`: 503 `not_ready`, 422 `invalid_audio` / `too_short` /
`invalid_request`, 413 `too_large` / `too_long`, 408 `timeout`, 401 `unauthorized`, 500 `bad_output` (NaN).

`labels` is `{"genres": [{"label": "pop", "prompt": "pop music"}], "moods": [...]}`: the format of
`prompts/*.json` of the repository. The AIR adapter reads that folder once and sends the six dictionaries with
every track; the service embeds a prompt once per process and keeps it in memory (the first track pays for
266 prompts, later tracks nothing). Each text goes through the model alone: upstream mean pools over the
padded positions of a batch, so a batched text vector would depend on its neighbours.

Answer (vectors cut):

```json
{
  "version": "0.1.0", "device": "cpu", "sample_rate": 24000, "duration": 213.333,
  "muq":   {"model": "OpenMuQ/MuQ-large-msd-iter", "revision": "0562a578...", "layer": 12, "layers": 13,
            "dimensions": 1024, "normalized": true, "pooling": "mean_pooling", "window_seconds": 10,
            "windows": 22, "frames": 5333, "analyzed_seconds": 213.333, "vector": [...]},
  "mulan": {"model": "OpenMuQ/MuQ-MuLan-large", "revision": "2e01c796...", "dimensions": 512,
            "normalized": true, "pooling": "mean_pooling", "window_seconds": 10, "windows": 22,
            "cohesion": {"mean": 0.946, "min": 0.898}, "analyzed_seconds": 213.333, "vector": [...]},
  "tags":  {"score_type": "cosine_similarity", "labels_hash": "<sha256 of the label sets>", "top_k": 10,
            "sets": {"genres": [{"label": "k_pop", "score": 0.4393, "support": 1.0}], "moods": [...]}},
  "timings_ms": {"muq": 0, "mulan": 0, "tags": 0}, "elapsed_ms": 0, "warnings": []
}
```

- `score` is a cosine similarity. It ranks the labels of one dictionary; it is not a probability and scores
  of different dictionaries are not comparable (the `vocals` prompts all score high on any vocal track).
- `support` is the share of the 10 s clips that have the label in the top 3 of its dictionary.
- `cohesion` is the cosine of every clip and the track vector (mean and minimum): low values say the track
  changes a lot.
- `segments=true` adds `segments: [{"start", "end", "vector"}]` to both parts (one unit vector per window).

## How a track is processed

ffmpeg decodes the upload to mono float32 at 24 kHz (the AIR adapter already sends `wav 24000 mono`).

- MuQ: consecutive windows of `MUQ_WINDOW_SECONDS` (10), one forward each, the hidden state `MUQ_LAYER`
  (-1: the last of 13, what upstream calls `last_hidden_state`) is summed over frames; the track vector is the
  mean over all frames (25 per second), L2 normalized. A tail shorter than 1 s is dropped. Memory is bounded by
  the window: about 70 MB of transient memory per second of window (measured: +0.7 GB at 10 s, +2.1 GB at 30 s,
  +4.3 GB at 60 s), so do not raise it without the RAM.
- MuQ-MuLan: 10 s clips (the `clip_secs` of the model), the last clip is filled with the start of the track as
  upstream does, `MUQ_BATCH` clips per forward; the unit clip latents are averaged and normalized again.
- Another `MUQ_LAYER` is another vector space: the adapter puts the layer into the embedding version.

The choice of the last layer is the upstream default, not the result of a retrieval benchmark.

## What the tags are good for

Checked on six tracks of known content: genres, instruments and moods were plausible (a techno instrumental:
`minimal_techno`, `tech_house`, `house` / `synthesizer`, `synth_bass`; an AI dubstep track: `dubstep`,
`future_bass`). **The `vocals` set cannot say that a track has no vocals**: like other contrastive models
MuQ-MuLan does not understand negation, a prompt with the word "vocals" in it ("music without vocals") scores
higher on vocal tracks than on the instrumental, where `no_vocals` ranked 11th of 24. Take vocal presence from
another provider (demucs, whisper, essentia) and read the `vocals` set only as a style hint on vocal tracks.

## Measured (2026-12-03)

Apple silicon, macOS arm64, native, CPU, 4 torch threads, torch 2.6.0, 10 s windows, `MUQ_BATCH=2`, on a
machine shared with ten other model services and swapping: the times are an upper bound.

| | |
|---|---|
| load (both models, warm disk / cold disk) | 26 s / 63 s |
| memory after load | 4.15 GB |
| memory with a track in flight | 4.5 GB steady, 5.96 GB peak (`MUQ_BATCH=2`) |
| track of 213 s / 246 s / 338 s / 325 s / 197 s / 195 s | 57 s (+24 s once for the 266 prompts) / 78 s / 84 s / 84 s / 51 s / 56 s |
| share of the time | about half MuQ, half MuQ-MuLan; tags of cached prompts < 0.3 s |

That is 0.25 to 0.3 s of wall time per second of audio. With 30 s MuQ windows the peak was 6.35 GB, hence
the 10 s default.

### Docker (2026-12-04, linux/arm64, Docker Desktop 6 CPU / 11.6 GB shared with other test containers)

Image `angelsyou/air-muq:dev`: 1.79 GB without weights (build about 3 min), weights 5.1 GB in the volume
(`python -m app.download`: 7 min, sha256 verified). Run with the flags of `compose.yaml` (read-only root,
tmpfs `/tmp`, `cap_drop: ALL`, `no-new-privileges`, uid 10001, weights volume read-only), `--memory 6g`,
`MUQ_BATCH=1`, 4 threads:

| | |
|---|---|
| ready after start | 43 to 63 s |
| memory after load / peak with tracks in flight (`docker stats`, 3 s samples) | 3.3 GiB / 5.24 GiB, no OOM at the 6 GiB limit |
| track of 213 s / 246 s / 338 s | 92 s (+29 s once for the 266 prompts) / 94 s / 124 s |
| `--network none`, track of 197 s | 84 s, healthcheck healthy |

The answers are identical to the native ones (cosine 1.000000 of both vectors, tag scores equal to the fourth
decimal). The container is about 0.4 s per second of audio on that shared VM. `compose.yaml` sets the limit to
8 GB for headroom; 6 GB works with the defaults, do not raise `MUQ_BATCH` or `MUQ_WINDOW_SECONDS` under it.
`MUQ_MODELS=muq` (1.6 GB after load) or `mulan` alone is the way to run it smaller. linux/amd64 and CUDA
(`compose.gpu.yaml`) were not built or run.

## Go

```go
c := client.New("http://air-muq:8090", "")
labels, _ := client.LoadLabels("prompts", client.Dictionaries...)
r, err := c.AnalyzeFile(ctx, "audio_24000_mono.wav", client.Options{Labels: labels})
```

```sh
go run ./services/muq/cmd/muqctl -op ready
go run ./services/muq/cmd/muqctl -file track.wav -prompts prompts [-segments] [-top 0]
go run ./services/muq/cmd/muqctl -op text -texts "dream pop,sad piano music"
```

## Tests

```sh
go test ./services/muq/...
python -m pytest -q services/muq/tests     # no weights needed
```

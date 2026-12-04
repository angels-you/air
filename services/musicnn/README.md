# musicnn service

Music tags and music embeddings of the [musicnn](https://github.com/jordipons/musicnn) taggers (Jordi Pons, MTG-UPF) as a local HTTP service. CPU only, no external API, nothing is trained, uploads are deleted when the request ends.

Two models are loaded once at start and answer every track:

| model | trained on | 50 tags |
|---|---|---|
| `MSD_musicnn` | Million Song Dataset (last.fm tags) | genres (rock, pop, indie, jazz, metal, hip-hop, house ...), moods (chill, mellow, sad, happy, party ...), eras (60s ... 00s, oldies), female/male vocalists, instrumental, guitar, acoustic, catchy |
| `MTT_musicnn` | MagnaTagATune | instruments (guitar, piano, violin, cello, flute, harp, sitar, drums, synth, strings, harpsichord), voice tags (vocal, no vocals, female voice, male voice, choir ...), genres (classical, techno, rock, opera, ambient ...), slow/fast, loud/quiet |

For every model the service returns:

- every tag with `mean`, `max`, `min` and `std` of its score over the 3 second windows of the track;
- the penultimate layer (200 values) mean pooled over the windows and scaled to unit length: a music embedding, `embedding_norm` is its length before scaling;
- with `taggram=true` the score of every tag in every window and the start of every window.

**Scores are sigmoid outputs of a multi-label tagger (`score_type: sigmoid_tag_activation`). The tags are scored independently, do not sum to 1 and are not calibrated probabilities. Scores of the two models are different scales: never average or compare them. The two embeddings are two different vector spaces.** Voice tags (`female vocalists`, `male voice` ...) are dataset tag names about how a voice sounds; they say nothing about who the performer is.

## How it works

`app/inference.py` builds the upstream graph (`musicnn.models.define_model`) and restores the upstream checkpoint once per model; the front end is the one of `musicnn.extractor`: 16 kHz mono, STFT 512/256, 96 mel bands, `log10(10000 x + 1)`, windows of 187 frames (2.992 s) without overlap. The tail shorter than a window is not analyzed (as upstream), `analyzed_seconds` says how much was. `tests/test_inference.py::test_matches_upstream_extractor` checks the numbers against `musicnn.extractor.extractor` itself. The upstream function is not used directly because it rebuilds the graph and reloads the weights on every call, and because its `features['penultimate']` is wrong for every window after the first (upstream 0.1.0 repeats the row of window 0; the taggram is right). The service reads the penultimate tensor per window, so its embedding is the mean over all windows.

At start the service pushes one silent window through the front end and both models (numba and TensorFlow warm up, about 20 s once); `/healthz` answers only after that.

Audio shorter than one window (2.98 s) is refused with `too_short`.

## Run

```sh
cp .env.example .env
docker compose up -d --build
curl http://127.0.0.1:8090/healthz
```

The image holds everything: TensorFlow 2.15.1 (CPU), the `musicnn==0.1.0` wheel from PyPI pinned by sha256 (code and both checkpoints, 29 MB) and ffmpeg. Nothing is downloaded at runtime; the container can run without network access. The build restores both checkpoints and runs them (`python -m app.smoke`), so an image that cannot infer does not build.

Platforms: `linux/amd64` (`tensorflow-cpu`, needs AVX) and `linux/arm64` (`tensorflow-cpu-aws`, the official aarch64 wheel of the same version). Build each platform on its own architecture or with a native builder: the amd64 TensorFlow wheel does not run under QEMU emulation without AVX.

Measured (Apple Silicon, tracks of 3.3 to 5.6 minutes, both models): the `linux/arm64` container with 4 cpus takes 2.9 to 4.9 s per track and peaks at 2.0 GB (the compose limit is 3 GB), it is healthy 10 to 25 s after start; native macOS takes 2.0 to 3.7 s with 0.75 GB. With 2 cpus the container needs about 7 s per track. The answers of the container and of the native run differ by at most 2e-6. `linux/amd64` was not built or run.

Without Docker (macOS arm64, Python 3.11):

```sh
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps musicnn==0.1.0
MUSICNN_THREADS=4 gunicorn --bind 127.0.0.1:8090 --workers 1 --threads 4 --timeout 900 app.server:app
pip install pytest && pytest tests
```

## Settings

| env | default | |
|---|---|---|
| `MUSICNN_MODELS` | `MSD_musicnn,MTT_musicnn` | models loaded at start; `MSD_musicnn_big` only when its checkpoint is in the installed package (source install, not in the PyPI wheel) |
| `MUSICNN_THREADS` | `4` | TensorFlow threads per model; give the container as many cpus |
| `MUSICNN_BATCH` | `8` | windows per session run |
| `MUSICNN_MAX_MB` | `400` | largest upload |
| `MUSICNN_MAX_SECONDS` | `1800` | longest audio |
| `MUSICNN_QUEUE_SECONDS` | `120` | one track is analyzed at a time; a request waits this long, then `429 busy` |
| `MUSICNN_TOKEN` | empty | when set, `/v1/*` wants `Authorization: Bearer <token>` |

## HTTP API

`GET /healthz` — readiness. The models are restored before the server listens, so an answer means they are loaded.

```json
{"status": "ok", "ready": true, "models": ["MSD_musicnn", "MTT_musicnn"], "library": "musicnn", "version": "0.1.0", "revision": ""}
```

`GET /v1/models` — the loaded models, their 50 labels and `embedding_dim`.

`POST /v1/analyze?models=MSD_musicnn,MTT_musicnn&embeddings=true&taggram=false` — the audio file is the raw request body (any container ffmpeg reads; the service converts to 16 kHz mono itself).

```json
{
  "library": "musicnn", "version": "0.1.0", "revision": "",
  "duration_seconds": 245.832, "analyzed_seconds": 245.344,
  "sample_rate": 16000, "window_seconds": 2.992, "windows": 82,
  "window_starts_seconds": null,
  "models": [
    {
      "model": "MSD_musicnn", "dataset": "Million Song Dataset",
      "score_type": "sigmoid_tag_activation",
      "tags": [{"tag": "rock", "mean": 0.31, "max": 0.82, "min": 0.01, "std": 0.2}],
      "embedding_layer": "penultimate", "embedding_aggregation": "mean_pooling",
      "embedding_dim": 200, "embedding_norm": 9.1, "embedding_normalized": true,
      "embedding": [0.01]
    }
  ],
  "elapsed_ms": 2100
}
```

`tags` holds all 50 tags in the order of the model vocabulary. With `taggram=true` every model also carries `taggram` (windows x 50, 4 decimals) and the answer `window_starts_seconds`.

Errors: `{"error": "text", "code": "..."}`.

| status | code | |
|---|---|---|
| 400 | `bad_request`, `invalid_audio` | unknown model or flag, empty body |
| 401 | `unauthorized` | |
| 413 | `too_large` | |
| 422 | `invalid_audio`, `too_short` | not decodable, too long, shorter than one window |
| 429 | `busy` | another track is still running after `MUSICNN_QUEUE_SECONDS` |
| 500 | `internal` | |

## Go client

`client/` (package `musicnn`) is a standard library client; `cmd/musicnn` prints the answer of the service:

```sh
go run ./services/musicnn/cmd/musicnn -url http://127.0.0.1:8090 -health
go run ./services/musicnn/cmd/musicnn -url http://127.0.0.1:8090 track.wav
go run ./services/musicnn/cmd/musicnn -taggram -models MTT_musicnn track.wav
```

AIR calls the service through `internal/providers/local/musicnn.go` (`MUSICNN_ENABLED`, `MUSICNN_URL`, `MUSICNN_API_KEY`, `MUSICNN_MODEL`, `MUSICNN_TIMEOUT`).

## Licences

- Code and the checkpoints shipped in the repository and in the PyPI wheel: ISC (`LICENSE.md` of jordipons/musicnn, "Copyright (c) Music Technology Group, Universitat Pompeu Fabra 2019"). The repository has no separate licence for the weights.
- The weights were trained on MagnaTagATune and on the Million Song Dataset with last.fm tags. These datasets have their own terms (research oriented; check the licence of the MagnaTagATune audio and of the last.fm tags). Whether that limits commercial use of the trained weights is a legal question the ISC text does not answer: an administrator decides before `commercial_allowed` is set in `config/providers.json`.
- TensorFlow: Apache-2.0. librosa: ISC. ffmpeg of Debian: GPL build, used as a separate program.

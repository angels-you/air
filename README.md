<p align="center">
  <img src="images/logo.svg" alt="AIR" width="160">
</p>

# AIR

AI Music Report

AIR (service name `reporter`) is a Go worker of the Music Angels platform. It takes jobs from NATS JetStream and downloads each audio file once. It measures the file with ffmpeg, ffprobe and Chromaprint, then runs every allowed analysis provider in parallel: local ML models (one container each), music intelligence APIs and catalogs. OpenAI combines the results into a structured music report. AIR publishes one JSON report per job.

AIR has no database and no job HTTP API. Its only state is in NATS: KV for job locks, and the Object Store for paid provider results and large reports.

**Music Angels never uses artist music to train AI.** AIR never trains or fine-tunes on uploaded tracks and never keeps source audio after a job.

**A provider you enable runs.** `<NAME>_ENABLED=true` with its keys is all it takes: AIR has no approval list and does not check the terms of a provider. Enabled external APIs receive audio or data, so read their terms on commercial use, training and unreleased music before you turn one on. [PROVIDERS.md](PROVIDERS.md) and [LICENSES.md](LICENSES.md) list what is known.

**Shipped defaults.** ffmpeg, chromaprint, librosa and the OpenAI summary and lyrics lookup are enabled. The lookup needs a transcription. Other providers are off. Every price in `config/pricing.json` is `null`, and with `REPORT_STRICT_BUDGET=true` (the default) a paid provider without a price is skipped. So out of the box AIR produces technical reports. See [First music report](#first-music-report).

- Source: [github.com/angels-you/air](https://github.com/angels-you/air)
- Images: `angelsyou/air`, and one image per local model, `angelsyou/air-<name>`

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [First music report](#first-music-report)
- [Docker Hub](#docker-hub)
- [Run](#run)
- [Configuration](#configuration)
- [Environments](#environments)
- [Job](#job)
- [Results in parts](#results-in-parts)
- [Report](#report)
- [Profiles](#profiles)
- [Budget](#budget)
- [Delivery and reliability](#delivery-and-reliability)
- [Local model services](#local-model-services)
- [Check page](#check-page)
- [Go client](#go-client)
- [gRPC](#grpc)
- [Observability](#observability)
- [Security](#security)
- [Tests](#tests)
- [Layout](#layout)
- [Licences](#licences)

## How it works

```
Music Angels API ──► NATS ai.air.in ──► AIR: validate ─ download ─ sha256 ─ ffprobe
                                                 │
                             plan: profile + options + config + budget
                                                 │
        ┌──────────── analyze (parallel, deadlines, budget reservations) ───────────────┐
        │ local: ffmpeg · chromaprint      model services (HTTP, one container each):   │
        │   librosa · CLAP · Demucs · Whisper · Essentia · All-In-One · MusiCNN · MERT  │
        │   · MuQ · PANNs · Basic Pitch · Condense                                      │
        │ APIs: OpenAI audio/transcribe · Gemini · Qwen · ReccoBeats · AudD · ACRCloud  │
        │ catalogs: MusicBrainz · Last.fm                                               │
        └───────────────────────────────────────┬───────────────────────────────────────┘
                     aggregate (provenance, BPM half/double time, dedupe)
                                                 │
                     OpenAI Summary (Responses API, strict JSON Schema)
                                                 │
Music Angels API ◄── NATS ai.air.result.<part> ◄── the parts, each as soon as it is ready; complete is the last
```

There is no message with the whole report. Each part is published on its own subject (`ai.air.result.base`, `ai.air.result.tone`, … ) as soon as the providers it is made of have ended, and `ai.air.result.complete` ends the job. See [Results in parts](#results-in-parts).

Not every provider in the diagram is ready. [PROVIDERS.md](PROVIDERS.md) lists the state of each one (`ready`, `unverified`, `unavailable`) and what decides whether it runs for a job.

## Quick start

This produces a technical report (ffmpeg, chromaprint, librosa) with no API key. You need Docker and an audio file on an `https` URL.

```bash
git clone https://github.com/angels-you/air.git && cd air

cp cmd/.env.example cmd/.env

docker pull angelsyou/air              # or build it: SKIP_TESTS=1 cmd/build.sh
cmd/services.sh build librosa          # the librosa model image, angelsyou/air-librosa:dev

MODELS=librosa cmd/run.sh              # a local NATS, the librosa service and air in the foreground
```

In a second terminal, send a job and wait for its report:

```bash
cmd/job.sh https://<your host>/song.flac 1 technical
```

`cmd/job.sh <audio url> [track id] [profile] [providers]` publishes the job to the local NATS of `cmd/run.sh` and prints the report when it arrives. `curl localhost:8080/providers` shows the state of every provider and why one would not run. `cmd/run.sh stop` removes the containers.

To check a file by hand without a URL, set `PORT=11000` and `PASS=<password>` in `cmd/.env` and open `http://localhost:11000`: see [Check page](#check-page).

## First music report

A music report needs the OpenAI summary. Three steps turn it on:

1. Set `OPENAI_API_KEY` and `OPENAI_SUMMARY_MODEL` in `cmd/.env`. The model has no default.
2. Fill the price of `openai_summary` in `config/pricing.json` from the official price page, or set `REPORT_STRICT_BUDGET=false`. In strict mode, the default, a provider without a price is skipped.
3. Restart `cmd/run.sh` and send a job with the `basic` profile: `cmd/job.sh https://<your host>/song.flac 1 basic`.

`cmd/run.sh` mounts the `config/` folder of the repository, so edits apply on the next start without a rebuild. Every other provider is enabled the same way: `<NAME>_ENABLED=true`, its keys and, for paid ones in strict mode, a price.

## Docker Hub

| Image | Content |
|---|---|
| `angelsyou/air` | The Go service: a static binary on `scratch` with ffmpeg, ffprobe and fpcalc. The config, prompts and schemas are in `/etc/reporter/`. linux/amd64 and linux/arm64. |
| `angelsyou/air-<name>` | One local model service each: `librosa`, `clap`, `demucs`, `whisper`, `essentia`, `allinone`, `musicnn`, `mert`, `muq`, `panns`, `basicpitch`, `songformer`, `condense`. linux/amd64 and linux/arm64; Essentia linux/amd64 only. |
| `angelsyou/air-<name>:<version>-gpu` | The CUDA build of `clap`, `demucs`, `whisper`, `allinone`, `mert`, `muq`, `panns`, `songformer`. linux/amd64. |

An image that contains model weights carries the licence of those weights, and several are non-commercial: read [LICENSES.md](LICENSES.md) before you use a model image.

### Pull and run

```bash
docker pull angelsyou/air

docker network create air
docker run -d --name nats --network air nats:2-alpine -js

docker run -d --name air --network air \
  -e NATS_URL=nats://nats:4222 \
  -v air-tmp:/tmp/reporter \
  -v "$PWD/config:/etc/reporter/config:ro" \
  --stop-timeout 75 \
  -p 8080:8080 \
  angelsyou/air
```

- **Environment.** Every key has a default in the code, and the image sets none. `NATS_URL` defaults to `nats://nats:4222`. Add `OPENAI_API_KEY` and `OPENAI_SUMMARY_MODEL` for the summary. Pass a whole file with `--env-file`; `docker run` takes its values literally, so the file must not quote values or put a comment after one.
- **`/tmp/reporter`** holds the audio of running jobs only. Mount a volume or a tmpfs there. The folder belongs to uid 10001, the user of the image.
- **`/etc/reporter/config`** holds `profiles.json` and `pricing.json`. The image ships every price as `null`. Mount your own folder with both files to set prices and profiles.
- **Ports.** 8080 is health, readiness, provider state and metrics. 11000 is the check page when `PORT=11000` is set; publish it with `-p 11000:11000`. gRPC listens on `GRPC_PORT` when it is set, for example 9090; publish it the same way.
- **Stop.** The image stops on SIGTERM and gives running jobs `SHUTDOWN_TIMEOUT` (60 s) to finish, so allow more than that with `--stop-timeout`.
- **Health.** The image has a `HEALTHCHECK` (`air health`). `air version` prints the version and `air providers` prints the state of every provider as JSON, for example `docker exec air air providers`.

The local models are separate containers that AIR reaches over HTTP at `<NAME>_URL`; nothing is shared on disk. See [Local model services](#local-model-services).

### Build locally

```bash
cmd/build.sh [version]          # go vet, go test, then angelsyou/air:<version> and :latest for the local platform
SKIP_TESTS=1 cmd/build.sh       # without the tests (no Go toolchain needed)
make image                      # the same as cmd/build.sh with the short git commit as the version

cmd/services.sh build [name...] # angelsyou/air-<name>:dev of the model services (default: all), one at a time
VERSION=1.0.0 cmd/services.sh build clap
```

The default version of `cmd/build.sh` is the short git commit, or `dev` outside a git checkout. The version is written into the image as `AIR_VERSION` and appears in the start log and the reports.

### Release

```bash
docker login

cmd/push.sh 1.0.0                         # angelsyou/air:1.0.0 and :latest, linux/amd64 + linux/arm64
NO_LATEST=1 cmd/push.sh 1.1.0-rc1         # without moving latest

cmd/services/index.sh 1.0.0               # every model image, one at a time, with the progress
cmd/services/index.sh status 1.0.0        # which ones are on Docker Hub, nothing is built
cmd/services/whisper.sh 1.0.0             # one image: angelsyou/air-whisper:1.0.0 and :latest
cmd/services/index.sh 1.0.0 librosa clap  # some of them

GPU=1 cmd/services/index.sh 1.0.0         # the seven GPU builds: angelsyou/air-<name>:1.0.0-gpu and :latest-gpu
```

- `cmd/push.sh` runs `go vet` and `go test` first (`SKIP_TESTS=1` skips them). It creates a `docker-container` buildx builder named `air` once and uses it for the multi-platform build.
- `cmd/services/index.sh` runs `cmd/services/<name>.sh` for each model, one at a time. Each builds linux/amd64 and linux/arm64 (Essentia: linux/amd64 only) and pushes the version tag and `latest` (`NO_LATEST=1` keeps `latest` where it is). No tests are run.
- It first asks Docker Hub which images of this version exist and prints the table; those are skipped (`FORCE=1` pushes them again). So a stopped or failed run is continued by the same command. A failed build is tried `PUSH_TRIES` times (3) and does not stop the other services. The build output goes to a log file per service.
- `cmd/services.sh push <version> [name...]` is the same command.
- Both push commands check that docker runs, buildx is present and you are logged in to Docker Hub (`SKIP_LOGIN_CHECK=1` skips the login check), and refuse the version `dev`. For `cmd/push.sh` without an argument the version is the git tag of HEAD, else the short commit.
- Some model images hold third-party weights with non-commercial or unresolved licences (see [LICENSES.md](LICENSES.md)): check them before you push those images to a public repository.
- With `GPU=1` the seven GPU services are built for linux/amd64 and tagged `<version>-gpu`; the other four have no GPU build and are left out.
- `make push VERSION=1.0.0` and `make push-models VERSION=1.0.0` call the same scripts.

### Deploy

```bash
cp cmd/deploy.example cmd/deploy.sh    # once: set IP, NATS and the keys at the top
cmd/deploy.sh                          # the server of IP, over ssh
cmd/deploy.sh 203.0.113.5              # another server
cmd/deploy.sh local                    # this machine, without ssh
```

`cmd/deploy.sh` is ignored by git, so the server and its keys stay local; [cmd/deploy.example](cmd/deploy.example) is the committed copy. The file is self-contained: it needs neither the repository nor any other file, only docker on the target (and ssh to it). It starts the model containers, stops the running air container (the jobs get 75 seconds to finish), pulls `angelsyou/air:<VERSION>`, starts it with `docker run` and prints the log, `/ready` and the containers.

- **Keys.** Every external provider has its variables at the top. A provider with its key (or model, contact) set gets `<NAME>_ENABLED=true`; an empty one is off. Any other key of `cmd/.env.example` is one more `-e KEY='value'` line.
- **Models.** `MODELS` lists the model services to run (default: eleven, about 16 GB of memory) from `angelsyou/air-<name>:<MODELS_VERSION>`; the ones left out are switched off in air. `songformer` is the twelfth and is not in the default list: add it to get the sections of a track without waiting for Demucs (the report takes `songformer` first when both run; on a CPU it is about as fast as `allinone`, on a GPU faster). `condense` is the thirteenth and is not in the default list either: add it once its image is pushed, and the listening models hear each track without its repeats ([Condensed audio](#condensed-audio)). A container that already runs the pulled image is left alone. The weights of essentia, muq and songformer are downloaded into their volumes before the first start.
- **Ports.** The model services are published on the server from port 20000: librosa 20000, clap 20001, demucs 20002, whisper 20003, essentia 20004, allinone 20005, musicnn 20006, mert 20007, muq 20008, panns 20009, basicpitch 20010, songformer 20011, condense 20012. `BIND` is the address (default `127.0.0.1`; `0.0.0.0` opens them to the network, and they have no password by default). air reaches them inside the docker network `air` by container name. Health and metrics of air are on `127.0.0.1:8080`; the check page on `PORT` when it is set (with `PASS`).
- **Budget.** The script sets `REPORT_STRICT_BUDGET=false` (`STRICT_BUDGET`), because the image ships no prices; set it to `true` when your image has them.

## Run

### Scripts

```bash
cmd/run.sh [version]                 # air (default tag: latest) with a local NATS, in the foreground
MODELS=1 cmd/run.sh                  # plus every model service with <NAME>_ENABLED=true in the env files
MODELS="librosa clap" cmd/run.sh     # plus exactly these
GPU=1 MODELS=1 cmd/run.sh            # the GPU images of the models
APP_ENV=stage cmd/run.sh             # another environment than the env file
NATS_URL=nats://host:4222 cmd/run.sh # an existing NATS instead of the local one
cmd/run.sh stop                      # stops air, the model services and the local NATS
```

`cmd/run.sh` creates the docker network `air-dev` and starts NATS with JetStream as the container `air-nats`, published on `127.0.0.1:4223` (`NATS_PORT`). It mounts the volume `air-tmp` on `/tmp/reporter` and the `config/` folder of the repository on `/etc/reporter/config`, and publishes port 8080 and the check page port when `PORT` is set. The model services it starts are the images `angelsyou/air-<name>:dev` that `cmd/services.sh build` makes.

### Docker Compose

```bash
cp cmd/.env.example cmd/.env             # set OPENAI_API_KEY, OPENAI_SUMMARY_MODEL ...
docker compose up -d nats air            # the Go service alone: local models report "unavailable"
docker compose --profile models up -d    # every local model service, or name some: air-librosa air-clap
docker compose --profile weights run --rm essentia-weights   # once: the Essentia weights into their volume
docker compose --profile weights run --rm muq-weights        # once: the MuQ weights
```

- Compose reads `cmd/.env` and, when they exist, `cmd/.env.common` and `cmd/.env.providers`.
- It publishes NATS on 4222, health on 8080 and the check page on 11000.
- The `air` container runs with a read-only root filesystem and without capabilities.
- To use your prices and profiles, uncomment the `./config:/etc/reporter/config:ro` volume of `air` in [docker-compose.yml](docker-compose.yml).
- The image tags come from `AIR_VERSION` and `AIR_SERVICES_VERSION`, both `latest` by default. Set `AIR_VERSION=<version>` and `AIR_SERVICES_VERSION=<version>` to pin a release, or let compose build the model images from `services/<name>`.

To send a job by hand, publish the JSON to `ai.air.in` on that NATS and watch the parts arrive, for example with the `nats` CLI: `nats sub 'ai.air.result.>'`, then `nats pub ai.air.in '<job json>'`. The job has ended when the message on `ai.air.result.complete` comes. `cmd/job.sh` does the same and prints every part.

### Without Docker

You need Go, ffmpeg, ffprobe and a NATS server with `-js` on the machine. `fpcalc` is needed for the fingerprint.

```bash
make run          # builds ./air and runs it: APP_ENV=development, config/prompts/schemas of the repository, NATS_URL default nats://127.0.0.1:4222
make providers    # the state of every provider and why it would not run
```

A binary started from the repository root reads the `cmd/.env*` files itself; the environment wins over them.

## Configuration

All env files live in `cmd/`:

| File | Purpose |
|---|---|
| [cmd/.env.example](cmd/.env.example) | The only committed one: every key with its default. `cp cmd/.env.example cmd/.env`. |
| `cmd/.env` | Your settings. It wins on a duplicate key. |
| `cmd/.env.common` | Optional: keys shared with other services, for example the OpenAI key. |
| `cmd/.env.providers` | Optional: the provider settings. |

`cmd/run.sh`, docker compose and a local `./air` load all three; a missing file is skipped. The real env files are ignored by git. The settings of each model container are in `services/<name>/README.md` and, where the service has one, `services/<name>/.env.example`.

The ones you must set:

| Key | Why |
|---|---|
| `NATS_URL` (and `NATS_TOKEN`, or `NATS_USER` / `NATS_PASSWORD`, or `NATS_CREDS`) | The queue |
| `OPENAI_API_KEY`, `OPENAI_SUMMARY_MODEL` | The summary. The model is not hard-coded. |
| `config/pricing.json` | The prices of the paid providers (or `REPORT_STRICT_BUDGET=false`) |

The JSON configuration, mounted at `/etc/reporter/config` in the image:

| File | Content |
|---|---|
| `config/profiles.json` | The analysis profiles |
| `config/pricing.json` | The prices |

Secrets can be set in the env files, in the environment, or as Docker secrets: `OPENAI_API_KEY_FILE=/run/secrets/openai` sets `OPENAI_API_KEY`. The logger redacts every configured secret and every URL query. An invalid configuration stops the start and lists every problem at once.

## Environments

`APP_ENV` accepts `dev`, `stage`, `prod` and `test`. The long names `development`, `staging` and `production` also work. The default is `production`.

- **prod** requires `PASS` when the check page is on.

The providers that run are the same in every environment: the enabled ones. Audio goes to every enabled external provider that has credentials, so test with synthetic or licensed audio, never with artists' music.

## Job

Published on `NATS_IN` (`ai.air.in`):

```json
{
  "job_id": "01KREPORTER0001",
  "id": 12345,
  "uid": 1001,
  "url": "https://storage.example.com/song.flac",
  "artist": "TFNY",
  "title": "It's All Right",
  "isrc": "",
  "unreleased": true,
  "created": 1796280000,
  "options": {
    "profile": "standard",
    "providers": [],
    "exclude": [],
    "summary": true,
    "lyrics": true,
    "max_cost": 0.1,
    "debug": false,
    "raw": false
  },
  "meta": {}
}
```

- `job_id` and `url` are required. The URL is `http` or `https` on any address, public or private: a job is trusted to come from the queue. AIR never logs it and never sends it to a provider.
- `id` is your track id: an integer or a string of at most 256 bytes. AIR never reads it; it comes back exactly as sent in every part of the report and in the progress events, so the sender does not have to remember the job. `meta` is echoed back as is in the `complete` part.
- Omitted option flags are `true`. A job can ask for less than the configuration allows, never more. `options.providers` cannot enable a provider that the configuration has off, and `options.exclude` removes providers from this job.
- `options.max_cost` can lower `REPORT_MAX_COST` but not raise it.
- `technical` may carry Bee's measurements of the same file. AIR reuses them only when their `sha256` matches the downloaded file.
- `summary: false` makes the job a technical analysis instead of a music report: the report has `summary: null`.
- `options.debug` (default `false`) adds the `debug` block to the report: the full result of every provider and the readings that were compared. `options.raw` needs `debug` too: raw provider answers appear at `debug.providers.<name>.raw`, and only when `RAW_RESULTS=true`. The check page always asks for `debug`.

The full rules are in [schemas/job.json](schemas/job.json) and [models/job.go](models/job.go).

## Results in parts

A job is answered in parts, and only in parts: there is no message with the whole report. Each part is published on its own subject as soon as the providers it is made of have ended, in any status, so the technical analysis is not held back by the structure or the summary. Subscribe to the parts you need, or to all of them with `ai.air.result.>`.

| Subject (default) | Key | Content | Ready when |
|---|---|---|---|
| `ai.air.result.base` | `NATS_RESULT_BASE` | `technical`: format, loudness, quality | ffmpeg ended |
| `ai.air.result.fingerprint` | `NATS_RESULT_FINGERPRINT` | `fingerprints`, `recognition`, `metadata` | Chromaprint, the recognition and catalog providers ended |
| `ai.air.result.tone` | `NATS_RESULT_TONE` | `music`: BPM, key, scale, Camelot, features, spectrum, rhythm, harmony, melody | the tempo and harmony providers ended: Essentia, librosa, the feature APIs |
| `ai.air.result.struct` | `NATS_RESULT_STRUCT` | `structure`: the sections; `time_signature`, `beats`, `downbeats`: the beat grid of the structure model, when it gives one | the structure providers ended |
| `ai.air.result.lyrics` | `NATS_RESULT_LYRICS` | `lyrics`: the language and the words; `stems`: the energy of the separated stems, when Demucs ran | the separation and transcription providers ended |
| `ai.air.result.genres` | `NATS_RESULT_GENRES` | `genres` of the summary | the summary ended |
| `ai.air.result.mood` | `NATS_RESULT_MOOD` | `mood`: moods, emotions, themes, activities, situations, seasons, time of day | the summary ended |
| `ai.air.result.sum` | `NATS_RESULT_SUM` | `summary`: descriptions, instruments, vocals, production, tags; `lyrics`: what the summary said about the words; `report`: the prompt and model | the summary ended |
| `ai.air.result.similar` | `NATS_RESULT_SIMILAR` | `artists`, `tracks` | the similarity providers and the summary ended |
| `ai.air.result.vectors` | `NATS_RESULT_VECTORS` | `embeddings` of the audio, from every model that returns one (CLAP, MERT, MuQ, Essentia, MusiCNN, PANNs), in one message per job | the audio embedding models ended |
| `ai.air.result.complete` | `NATS_RESULT_COMPLETE` | the end of the job, without its data: the status, `parts` (the state of every part), `providers`, `cost`, `usage`, `warnings`, `meta` | always last |

Every part starts with the same head:

```json
{
  "schema_version": 3,
  "job_id": "01KREPORTER0001",
  "id": 12345,
  "uid": 1001,
  "part": "tone",
  "status": "complete",
  "elapsed_ms": 4200,
  "updated": 1796280005,
  "providers": {"librosa": {"status": "complete", "model": "librosa", "elapsed_ms": 3900}},
  "provenance": {"music.bpm": {"provider": "librosa", "method": "beat_tracking"}},
  "music": {}
}
```

- `id` is the track id of the job, in every part: a reader needs nothing else to know which track a part belongs to.
- `status` of a part: `complete` when every provider of the part that ran answered, `partial` when some failed (the data is what the others gave), `failed` when none answered and one failed or the job failed (then `errors` holds the job errors), `skipped` when the part was not asked for or no provider of it ran (off, unavailable, over the budget). The summary parts are `failed` whenever a summary was asked for and there is none. A provider that did not run is not a failure, as in the status of the job.
- **Every part of a job is published, whatever happened**: a reader never waits for a part that will not come. A job that fails before its analysis publishes every part as `failed`.
- The parts of a job come in no fixed order, except that `complete` is the last. `elapsed_ms` is the time from the start of the job to the part.
- The data of a part is the block of the [report](#report) with the same name, cut out of it: a part never holds a value the report does not. The only split is the lyrics: the `lyrics` part has the transcription and does not wait for the summary, and what the summary said about the words (`summary`, `topics`, `keywords`, `sentiment`, `explicit`, `translation`) is in the `sum` part.
- `genres`, `mood` and `sum` are one answer of the summary model, so they are published at the same moment.
- A part waits only for the providers that feed it. `tone` is the work of Essentia and librosa (then of the feature APIs) and never waits for the structure model or for Demucs: the tempo and the key are not taken from a structure model. Its beat grid and time signature are in `struct`, and the stems are in `lyrics`. When only a structure model ran, `music.bpm` is `null`.
- `vectors` holds the audio embeddings only. Text embeddings (`OPENAI_EMBEDDINGS_ENABLED`, off by default) are vectors of the generated description, mood and search text and of the transcribed lyrics; they are not published in any part.
- The message id is `<job_id>.<part>`: the stream drops a repeat within `NATS_DUPLICATE_WINDOW`. A part too large for a NATS message is stored in the Object Store and published as its head with `object` (`bucket`, `name`, `size`, `sha256`); the vectors always go this way when they exceed `EMBEDDINGS_MAX_INLINE_BYTES`.

The shapes are in [schemas/part.json](schemas/part.json) and [models/parts.go](models/parts.go).

## Report

The report is how AIR holds the result of a job inside: the check page shows it, and every part message is a block cut out of it. It is not published over NATS.

```json
{
  "schema_version": 3,
  "job_id": "01KREPORTER0001",
  "id": 12345,
  "uid": 1001,
  "status": "complete",
  "profile": "standard",
  "created": 1796280000,
  "started": 1796280001,
  "finished": 1796280015,
  "elapsed_ms": 14000,
  "summary": {},
  "music": {},
  "structure": [],
  "lyrics": {},
  "technical": {},
  "similar_artists": [],
  "similar_tracks": [],
  "recognition": [],
  "metadata": {},
  "embeddings": [],
  "fingerprints": [],
  "provenance": {},
  "providers": {},
  "report": {},
  "cost": {},
  "usage": {},
  "warnings": [],
  "errors": [],
  "meta": {},
  "debug": {}
}
```

`schema_version` is 3. `parts` (not shown) is the state of every part message by key: `{"status", "providers"}`. `summary` is `null` in a technical analysis. `meta` is the `meta` of the job, and `debug` is there only when the job has `options.debug`.

The blocks are independent:

| Block | Source |
|---|---|
| `technical` | ffmpeg/ffprobe measurements: duration, codec, bit depth, LUFS, LRA, true and sample peak, RMS, clipping, DC offset, silence, stereo correlation, embedded metadata. GPT never touches them. |
| `music` | Algorithmic values: BPM, key, scale, Camelot, time signature, beats, downbeats, features, spectral, rhythm, harmony, melody, stems. The provider of a value is in `provenance`. |
| `summary` | The OpenAI report: descriptions, genres, moods, vocals (acoustic only), production, activities, tags, uncertainties, contradictions, search text |
| `lyrics` | The most reliable transcription. Never completed by GPT. With Whisper in its default language mode: the language of the vocals only (`available: false`, no text). |
| `structure` | Sections of the track (`start`, `end`, `label`, `confidence`, `provider`) from the first structure provider that answered: `songformer`, `allinone`, `cyanite`. `label` is a section type of `models/section`: `intro`, `verse`, `pre`, `chorus`, `bridge`, `instrumental`, `solo`, `break`, `outro`, `silence`, `unknown`. A chorus is an item with `label: "chorus"`. |
| `similar_artists`, `similar_tracks` | Each entry has a `method` (`audio_similarity`, `embedding_similarity`, `metadata_similarity`, `catalog_recommendation`, `style_inference`) and its `provider`. GPT suggestions are `style_inference` with `score: null`. |
| `embeddings` | Vectors per space with model, dimensions, normalization and hashes (`input: "condensed"` when the model heard the track without its repeats, see [Condensed audio](#condensed-audio)): `audio` and `audio_segments` from the audio models, and `description`, `lyrics`, `mood`, `search` only when the text embeddings are on. They are validated and never sent to GPT. The `vectors` part carries the audio spaces only. |
| `fingerprints`, `recognition` | Chromaprint fingerprints and a list of candidates from audio or lyrics |
| `provenance` | The source of each value |
| `providers` | One short entry per provider: `status`, `model`, `elapsed_ms`, `reused`, `warnings`, `error` (`code`, `message`, `retryable`) |
| `metadata` | Catalog data only (MusicBrainz and the like) |
| `debug` | Only with `options.debug`: `providers.<name>` (the full result: kind, adapter and model version, attempts, audio seconds, segments, features, data, usage, cost, raw), `bpm_candidates`, `key_readings`, `feature_readings`, `lyrics_alternatives`, `analyzed` (the fragments that were analyzed) |
| `cost`, `usage` | Estimated USD per provider and in total (`estimated: true`, never billing); tokens and audio seconds |
| `report` | Prompt version and SHA-256, schema version and SHA-256, model and response id of the summary |

Status:

- `complete`: every required stage and every available provider that was asked for finished.
- `partial`: there are useful results, but a provider failed or timed out, or the summary of a music report is missing.
- `failed`: no technical analysis is possible, for example an invalid job, download or audio. `errors` has the job-level code.
- `cancelled`: a check that was cancelled on the check page.

Unknown values are `null`, never `0`. The full shape is in [schemas/result.json](schemas/result.json) and [models/result.go](models/result.go).

**What is not repeated.** Each fact lives once. Sections are only in `structure`, and the choruses are its items with label `chorus`. Per-provider details and the readings of providers against each other (BPM candidates, key readings, alternative transcriptions) are only in `debug`. A provider failure is only in `providers.<name>.error`; `errors` holds job-level errors.


**Recognition.** Schema 3 returns a flat array in both the gRPC report and the NATS `fingerprint` part. An empty array means no candidates. Check the provider statuses for skipped or failed checks. The updated Go clients also read schema 2 and flatten the old object and its nested matches. Upgrade consumers before the worker.

```json
"recognition": [
  {"matched": true, "provider": "audd", "method": "audio_fingerprint", "artist": "A", "title": "T", "score": null, "offset": null},
  {"matched": true, "provider": "openai_lyrics", "method": "lyrics_inference", "artist": "A", "title": "T", "score": null, "offset": null}
]
```

- AIR preserves each source and its ranking, including independent matches for the same song. Provenance uses `recognition.0`, `recognition.1` and so on.
- `openai_lyrics` sends only the selected transcription to `OPENAI_SUMMARY_MODEL` in a separate request. It can run with `summary=false`. Language detection alone skips the lookup. Set `WHISPER_MODE=transcribe` for words from Whisper.
- A lyrics candidate suggests a song. Several recordings can share the words. Only audio providers supply recording IDs, timestamps and scores.
- `OPENAI_LYRICS_ENABLED` defaults to true under `OPENAI_ENABLED`. Use `options.exclude` to skip `openai_lyrics` per job. With an explicit provider list, include both a transcription source and `openai_lyrics`. The lookup has separate usage and cost and uses the `openai_summary` price for the same model unless it has its own price entry.


**Runpod CLAP.** With `CLAP_DEVICE=runpod`, `providers.clap.tags` holds the model’s ranked labels even when summary is off. Compare cosine similarities only within a dictionary. The API receives the rankings in the complete part. The summary keeps its own genre reference and mood fields.

**Genres.** `summary.genres` names only genres of the reference [prompts/refgenres.txt](prompts/refgenres.txt). The model translates every genre and style the providers found into the keys of the reference; a label that is not in it cannot be returned, because the keys are an enum of the response schema.

```json
"genres": {
  "primary": "pop",
  "secondary": ["pop.synth", "pop.dream", "indie.electronic"],
  "related": ["alternative.newwave", "alternative.shoegaze"],
  "ids": {"primary": 1, "secondary": [2, 3, 303], "related": [208, 204]}
}
```

- `primary` is the genre family of the whole track: always one of the genres marked `#root` in the file (`pop`, `rock`, `rnb` …), never a subgenre. `secondary` holds the specific genres heard in the track, strongest first, and `related` the neighbouring genres for discovery. A key appears once.
- `ids` are the numbers of the keys: the `iota` of a line, or the number of the line before plus one. They follow the order of the file, so the consumer needs the same file; the keys do not change when lines are added.
- The file is one genre per line, `key //iota=1 title{Pop} …`. The key, `title{}` and `#root` are read; a key with dots is a subgenre of the key before its last dot. In a file without `#root` marks every key may be primary. AIR does not start when the file has a broken line, a repeated key or number, more than 1000 genres or more than 15 000 characters of keys (the limits of a response schema).
- The reference adds about 7 500 input tokens to every summary; it is the same for every job, so the provider can cache part of it.
- `report.schema_sha256` changes with the reference. Without the file, genres are free normalized tags and `ids` is absent.
- Provider tags in `debug.providers` keep the labels of their own models.

**Progress.** Optional events on core NATS, on the subject of `NATS_PROGRESS`: `{job_id, id, stage, progress, providers_total, providers_complete, providers_failed, updated}`. The key has no default in the code, so nothing is sent until it is set; `cmd/.env.example` sets it to `ai.air.progress`. `PROGRESS_ENABLED=false` turns the events off. The value is approximate and never goes down.

## Profiles

Profiles are defined in [config/profiles.json](config/profiles.json), not in code:

| Profile | Providers |
|---|---|
| `runpod` | FFmpeg and CLAP only. [Runpod setup and Music Angels integration](docs/runpod/plan.md). |
| `runpod_bundle` | FFmpeg and [one GPU upload for CLAP, Demucs, All-In-One and Whisper](docs/runpod/bundle.md). Opt-in for evaluation. No summary or provider overrides. |
| `technical` | ffmpeg, chromaprint, librosa. No summary. |
| `local` | Every local model plus OpenAI lyrics lookup, summary and embeddings |
| `basic` | ffmpeg, librosa, chromaprint, OpenAI summary and embeddings |
| `standard` | basic + CLAP, OpenAI audio, Whisper, OpenAI lyrics lookup, ReccoBeats, MusicBrainz, and Condense for the three that listen |
| `advanced` | standard + Demucs, All-In-One, Gemini, Cyanite, Last.fm, MusicAtlas, AIMS |
| `full` | Every enabled and allowed provider. With `RUNPOD_BUNDLE_FULL=true`, one GPU request replaces individual CLAP, Demucs, All-In-One and Whisper calls. |
| `custom` | `options.providers` of the job |

A profile names candidates. A provider of the profile still runs only when it is enabled, configured and within the budget; the order of these checks is in [PROVIDERS.md](PROVIDERS.md). `REPORT_DEFAULT_PROFILE` (`standard`) is used when a job names none.

ffmpeg always runs. The summary runs last, after the analyzers or their deadline (65 % of `REPORT_TIMEOUT`), and the text embeddings, when on, run after the summary.

## Budget

The budget is the smaller of `REPORT_MAX_COST` and `options.max_cost`; `0` means no limit.

- Before a paid provider runs, AIR estimates its cost and reserves it atomically. The summary is reserved first.
- A provider that does not fit is skipped with `budget_exceeded`.
- With `REPORT_STRICT_BUDGET=true`, a provider without a price is skipped with `price_unknown`.
- **AIR ships `config/pricing.json` with every price `null`.** Fill the prices from the providers' official pages. Until then, paid providers, the OpenAI summary included, do not run in strict mode.
- Costs in a report are estimates from these prices, never billing.

## Delivery and reliability

- The consumer is a durable pull consumer with explicit ack. Every instance shares it, so instances scale horizontally.
- While a job runs, AIR calls `InProgress()` every `NATS_ACK_WAIT/3` and refreshes the job lock.
- The parts of a report are published while the job runs. A part that could not be published then (NATS away) goes out at the end of the job. AIR acks a job only after JetStream confirmed every part and the `complete` part.
- **Idempotency.** A job lock in KV stops two instances from running the same `job_id` at once; a crashed instance's lease expires and another takes over. A delivery whose report is already stored republishes its parts without a new analysis. Paid provider results are stored as they finish and reused by the next delivery of the same file (same sha256).
- **Retries.** A retryable failure before any paid work (download, network) is nak'ed with exponential backoff and jitter until `NATS_MAX_DELIVER`. Partial and complete reports are final.
- Delivery is at least once. A request in flight during a crash can be billed twice. AIR sends provider idempotency keys where an API supports them. The result stream drops duplicate message ids (`<job_id>.<part>`) within `NATS_DUPLICATE_WINDOW`, but consumers should still deduplicate by `job_id` and part.
- **Shutdown.** On SIGTERM, running jobs get `SHUTDOWN_TIMEOUT` to finish. Unfinished jobs are nak'ed at once, and temp folders are always removed. Stale job folders from a crash are cleaned at start and every `TEMP_TTL/4`.
- With `NATS_SETUP=true`, the default, AIR creates or updates its streams and buckets at start.

## Local model services

Each local model is its own HTTP service in `services/<name>/`: a Python server, a Dockerfile, a Go client, a command line tool and a README ([librosa](services/librosa/README.md), [clap](services/clap/README.md), [demucs](services/demucs/README.md), [whisper](services/whisper/README.md), [essentia](services/essentia/README.md), [allinone](services/allinone/README.md), [musicnn](services/musicnn/README.md), [mert](services/mert/README.md), [muq](services/muq/README.md), [panns](services/panns/README.md), [basicpitch](services/basicpitch/README.md), [songformer](services/songformer/README.md)). `services/condense` is one more service of the same shape without a model: see [Condensed audio](#condensed-audio).

The model services are optional. The Go service starts without them, and a service that does not answer makes its provider `unavailable`; it never fails the job. Each one loads its model once and keeps it in memory, so no interpreter or model starts per track. Weights are inside the images, except Essentia, MuQ and SongFormer, whose weights are downloaded once into a volume. Inference needs no internet. Enable a model in AIR with `<NAME>_ENABLED=true`; the default `<NAME>_URL` is `http://air-<name>:<port>`, the container name both the scripts and compose use.

```bash
cmd/services.sh build [name...]     # build the images (default: all), one at a time
cmd/services.sh weights             # once: the Essentia, MuQ and SongFormer weights into their volumes
cmd/services.sh up [name...]        # start in the docker network air-dev
cmd/services.sh status              # state and health of every service
cmd/services.sh stop [name...]      # stop and remove
```

`VERSION` selects the image tag (default `dev`). `PUBLISH=1` also publishes each service on `127.0.0.1:20000` … `20012` for the command line tools in `services/<name>/cmd`. The containers run read-only, as a non-root user, without capabilities and with a memory limit.

The first eleven together need about 9 GB of memory idle and up to 16 GB while working; SongFormer adds about 3.5 GB idle and 5 GB while working; Condense holds no weights and runs under a 2 GB limit. A full local report of a five-minute track took about 12 minutes on 6 CPU cores with Whisper transcribing; Demucs and All-In-One are the long ones, and Whisper in its default language mode takes seconds. On a small machine start a subset.

Several models have non-commercial weights or an AGPL licence. [LICENSES.md](LICENSES.md) has the table. AIR does not check licences: a model runs whenever it is enabled.

### Condensed audio

A song repeats itself: the chorus sounds three times, the second verse sounds like the first. A model that describes what a track sounds like learns nothing from the repeats, and its time grows with the length. The `condense` provider (`CONDENSE_ENABLED`, off by default; `services/condense`, plain signal analysis with librosa, no model weights) finds the parts that repeat in the 22050 Hz mono mix and answers a cut list: the parts to keep so that each sounds once, about 40 to 50 % of a usual song. It returns times only. AIR cuts the audio itself from the original (or from the vocals stem) in one ffmpeg run, with a 15 ms fade at every cut, in the format each provider asks for.

| Reads the condensed version | Always reads the whole track |
|---|---|
| `clap`, `mert`, `muq`, `musicnn`, `panns`; `whisper` in the language mode; `openai_audio`, `gemini`, `qwen`, `qwen_local` (their clip is the best ranked parts within their duration limit instead of one window) | `ffmpeg`, `chromaprint`, `librosa`, `essentia`, `songformer`, `allinone`, `demucs`, `basicpitch`, `whisper` in the transcribe mode, `openai_transcribe`, `reccobeats`, `audd`, `acrcloud`: measurements, structure, lyrics and recognition need every second |

`CONDENSE_PROVIDERS` is the list on the left; a provider taken out of it reads the whole track again. The rules:

- The cut is used only when it removes something: a cut list that keeps 90 % of the track or more is ignored (`providers.CondenseMaxRatio`).
- A track shorter than `CONDENSE_MIN_DURATION` (90 s) is not condensed and the service is not asked: the provider is `skipped`.
- Nothing depends on it. When `condense` is off, unavailable, skipped or failed, every provider reads exactly what it read before; a condensed file that cannot be made is replaced by the original the same way.
- `CONDENSE_MAX_SECONDS` caps the condensed version: the segments are taken by their rank (the most representative first) until the limit is full.
- Times in the report are always times of the track. A provider that read the condensed version lists the kept parts in its `segments` with the label `condensed` (`debug.analyzed`), and its `audio_seconds` is the condensed length. `clap`, `mert` and `muq` read the whole track when `*_RETURN_SEGMENTS` is on, because the vector of a window belongs to its place in the track. `panns` leaves its tag timeline out when it read the condensed version. The windows `whisper` detected the language on are given in seconds of the track.
- An embedding made from the condensed version carries `"input": "condensed"`. It is a vector of the same space as one made from the whole track, but not of the same audio: compare like with like when you rebuild an index.

### CPU mode and GPU mode

The model services have two builds. The CPU build is the default and runs anywhere (linux/amd64 and linux/arm64; Essentia amd64 only). The GPU build is for an NVIDIA host (linux/amd64):

| | CPU mode | GPU mode |
|---|---|---|
| Build | `cmd/services.sh build` | `GPU=1 cmd/services.sh build` |
| Start | `cmd/services.sh up` or `MODELS=1 cmd/run.sh` | `GPU=1 cmd/services.sh up` or `GPU=1 MODELS=1 cmd/run.sh` |
| Compose | `docker compose --profile models up -d` | `docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile models up -d --build` |
| Images | `angelsyou/air-<name>:<version>` | `angelsyou/air-<name>:<version>-gpu` for clap, demucs, whisper, allinone, mert, muq, panns, songformer; the CPU image for librosa, essentia, musicnn, basicpitch, condense |
| Whisper model | `base`, `int8` (the language of the vocals; `small` or larger for lyrics) | `large-v3-turbo`, `float16` (`WHISPER_GPU_MODEL`, `WHISPER_GPU_COMPUTE_TYPE`) |

The GPU images use torch 2.7.1 built for CUDA 12.8 (Whisper: the CUDA 12.8 + cuDNN 9 base image). These are the first builds that support the RTX 50 and RTX PRO Blackwell cards; they also run on older cards. In GPU mode set `<NAME>_DEVICE=cuda` for these eight providers in the environment of `air` (`cmd/run.sh` does it with `GPU=1`): they then queue under `GPU_CONCURRENCY` instead of `CPU_CONCURRENCY`.

The host needs the NVIDIA driver (570 or newer for Blackwell) and the NVIDIA Container Toolkit. On Ubuntu 24.04:

```bash
sudo ubuntu-drivers install            # or the driver package of the vendor; reboot; nvidia-smi must show the card
# the toolkit: add the repository as in the NVIDIA Container Toolkit install guide, then
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
cmd/services.sh gpu                    # the card as docker sees it and the device of every running service
```

On a 14-core host with one 24 GB card, start with `WORKERS=2`, `PROVIDER_CONCURRENCY=8`, `CPU_CONCURRENCY=4`, `GPU_CONCURRENCY=2`. The seven GPU models together hold well under 24 GB, but two jobs at once can each run Demucs and All-In-One: raise `GPU_CONCURRENCY` only after watching `nvidia-smi` under load.

The GPU builds have not been run on a GPU by the authors: the first start on your server is their test. `cmd/services.sh gpu` shows whether each service really loaded its model on `cuda`.

## Check page

An embedded html page for checking tracks by hand: upload a file or drag and drop it, and read the whole report. The page shows technical values, music features, the summary, lyrics, structure, similar artists and tracks, recognition, embeddings, fingerprints, every provider with its status and reason, cost and usage, and the full JSON (copy or download).

- `PORT=11000` turns the page on. An empty `PORT` means no page. It must differ from `HEALTH_PORT`.
- `PASS` is the page password. It is required in prod, and AIR warns at start when it is missing elsewhere. Sessions use a signed HttpOnly SameSite=Strict cookie. Five wrong passwords from one address within 10 minutes block that address. State-changing calls need the header `X-AIR-Request: 1`.
- `WEB_JOBS` limits how many checks run at once. More checks wait in a queue.
- Page checks use the same pipeline as NATS jobs, including the plan, budget and providers. You can pick the profile on the page. Nothing is published to NATS. Reports stay in memory for an hour, at most 200 of them. If the same file is uploaded again with the same profile, the earlier report is reused and nothing is paid twice. Uploads go to `TEMP_DIR/job-web-*` and are deleted when the check ends.

API: `GET /api/session`, `POST /api/login`, `POST /api/logout`, `GET /api/info`, `POST /api/checks` (multipart `file` and optional `profile`), `GET /api/checks`, `GET /api/checks/{id}`, `DELETE /api/checks/{id}`.

## Go client

There are two public clients, one per transport, both in the types of `github.com/angels-you/air/models`: `github.com/angels-you/air/client/nats` (package `airnats`) over NATS JetStream, described here, and `github.com/angels-you/air/client/grpc` (package `airgrpc`), described in [gRPC](#grpc). `client.NewJob` of `github.com/angels-you/air/client` makes a job for either.

Over NATS, sending a job and receiving its results are two independent sides: the sender gives the track id and forgets the job, and every result carries that id.

```go
c, err := airnats.New(ctx, airnats.Config{URL: "nats://nats:4222", Durable: "backend"})
defer c.Close()

// 1. send a job with the track id (an integer or a string) and forget it
job := client.NewJob(12345, "https://storage.example.com/song.flac") // new job_id, default options
job.UID, job.Artist, job.Title = 1001, "TFNY", "It's All Right"
job.Options.Profile = "standard"
err = c.Send(ctx, job)

// 2. elsewhere: each part as soon as it is ready, the track id in v.ID
stop, err := c.SubscribeBase(func(v models.ResultBase) { saveTechnical(v.ID, v.Technical) })
stop, err = c.SubscribeTone(func(v models.ResultTone) { saveMusic(v.ID, v.Music) })
stop, err = c.SubscribeGenres(func(v models.ResultGenres) { saveGenres(v.ID, v.Genres) })
stop, err = c.SubscribeVectors(func(v models.ResultVectors) { index(v.ID, v.Embeddings) })
stop, err = c.SubscribeComplete(func(v models.ResultComplete) { done(v.ID, v.Status, v.Cost.Total) })
```

| Subscription | Handler gets | Data |
|---|---|---|
| `SubscribeBase` | `models.ResultBase` | `Technical` |
| `SubscribeFingerprint` | `models.ResultFingerprint` | `Fingerprints`, `Recognition`, `Metadata` |
| `SubscribeTone` | `models.ResultTone` | `Music` |
| `SubscribeStruct` | `models.ResultStruct` | `Structure`, `TimeSignature`, `Beats`, `Downbeats` |
| `SubscribeLyrics` | `models.ResultLyrics` | `Lyrics`, `Stems` |
| `SubscribeGenres` | `models.ResultGenres` | `Genres` |
| `SubscribeMood` | `models.ResultMood` | `Mood` |
| `SubscribeSum` | `models.ResultSum` | `Summary`, `Lyrics` (the analysis of the words), `Report` |
| `SubscribeSimilar` | `models.ResultSimilar` | `Artists`, `Tracks` |
| `SubscribeVectors` | `models.ResultVectors` | `Embeddings` of the audio |
| `SubscribeComplete` | `models.ResultComplete` | the job status, `Parts`, `Providers`, `Cost`, `Usage`, `Warnings`, `Meta` |

Every handler value embeds `models.PartHead`: `ID` (the track id), `JobID`, `UID`, `Part`, `Status`, `ElapsedMS`, `Providers`, `Provenance`, `Errors`. Check `Status` before using the data: a part comes for every job, also as `failed` or `skipped`. An integer id comes back as an `int64`, a string id as a `string`, both exactly as sent.

- With `Config.Durable` each subscription is a durable consumer named `<durable>_<part>`: instances with the same name share the parts, a part is acked when the handler returns, and reading goes on where it stopped, so nothing is lost while the reader is down. Without it a subscription sees only the parts published while it is open.
- `stop()` ends a subscription.
- A part too large for a NATS message arrives as a reference and the client reads it from the Object Store before calling the handler.
- Delivery is at-least-once: a handler must be idempotent by `JobID` and `Part`.
- The subjects default to those of the service; `Config.Subjects` sets the subject of a part when the service has its own `NATS_RESULT_*`.

The other calls:

| Call | Use |
|---|---|
| `Send(ctx, job)` | Publish the job; returns when JetStream stored it. `job_id` is the message id: a repeat inside the duplicate window returns `ErrDuplicate`. |
| `Progress(fn)` | Progress events of every job, from the subject in `Config.Progress` (the `NATS_PROGRESS` of the service; no default: `ErrNoProgress` when empty). Plain messages, lost while disconnected. |
| `Use(nc, cfg)` | A client on your own `*nats.Conn`. |

Start from `client.NewJob` or `models.DefaultOptions()`: the zero `models.Options` turns every block off. A failed job reaches the handlers like any other: every part comes with status `failed`. The subject and stream names default to those of the service (`Config.In`, `Subjects`, `StreamOut`); the progress subject is set explicitly. The service must have started once, because it creates the streams.

## gRPC

A second way in, off by default: one call is one job, answered with the whole report in one response. `GRPC_PORT` turns it on and `GRPC_TOKEN` is required with it. The Go client is `github.com/angels-you/air/client/grpc`. The contract, the behaviour, the keys and the client are described in [docs/grpc/spec.md](docs/grpc/spec.md).

## Observability

All on `HEALTH_PORT` (8080):

- `GET /health`: liveness.
- `GET /ready`: checks NATS, ffmpeg and the temp folder.
- `GET /providers`: the state of every provider; no secrets.
- `GET /metrics`: Prometheus (`METRICS_ENABLED=false` removes it).

Metrics:

| Metric | Meaning |
|---|---|
| `reporter_jobs_total{status}` | Finished jobs by status |
| `reporter_jobs_failed_total{code}` | Job-level failures by code |
| `reporter_jobs_partial_total` | Partial jobs |
| `reporter_jobs_redelivered_total` | Deliveries after the first |
| `reporter_jobs_republished_total` | Stored reports sent again without analysis |
| `reporter_jobs_duration_seconds` | Histogram of whole jobs |
| `reporter_active_jobs` | Jobs running now |
| `reporter_provider_requests_total{provider,status}` | Provider results by status |
| `reporter_provider_errors_total{provider,code}` | Provider failures by code |
| `reporter_provider_duration_seconds{provider}` | Histogram of provider runs |
| `reporter_provider_cost_usd_total{provider}` | Estimated cost |
| `reporter_provider_http_total{provider,class}` | HTTP answers by class (2xx, 4xx, 429, 5xx) |
| `reporter_provider_retries_total{provider}` | HTTP retries |
| `reporter_download_bytes_total` | Downloaded bytes |
| `reporter_audio_seconds_total` | Analyzed track seconds |
| `reporter_input_tokens_total{provider}`, `reporter_output_tokens_total{provider}` | Tokens |
| `reporter_budget_exceeded_total{provider}` | Providers skipped by the budget |

Labels never hold a job, track or artist. Logs are structured (`LOG_FORMAT=json` or `text`).

## Security

- **Download.** The url of a job is not checked: any `http` or `https` address is read, private ones included. Whoever can publish to the queue can make AIR fetch any address it reaches, so keep the queue closed. The limits are 3 redirects and the file size (`DOWNLOAD_MAX_SIZE`).
- **Audio.** The real format comes from ffprobe; AIR never trusts the extension or MIME. Duration limits apply (`AUDIO_MAX_DURATION`). ffmpeg runs with argument lists, never a shell, under timeouts.
- **Containers.** Every image runs as a non-root user; `air` is uid 10001 on `scratch`. Compose runs `air` with a read-only root filesystem, and compose and `cmd/services.sh` run the model services read-only and without capabilities.
- **Temp files.** Each job gets a private temp folder, removed on success, error, timeout, panic and shutdown. Stems are never kept.
- **Untrusted text.** Lyrics, tags, metadata and provider answers are passed to GPT as untrusted data. GPT gets no URLs, file paths, credentials, embeddings or fingerprints.
- **Secrets.** Never in git: only `cmd/.env.example` is committed. Logs redact secrets and presigned URLs.

## Tests

```bash
cmd/test.sh        # go vet and go test -race -count=1 ./...
```

- External APIs are covered with mock HTTP servers.
- The audio tests need ffmpeg and ffprobe, and the NATS tests start a real `nats-server -js`. Each is skipped when its tool is not in `PATH`.
- Audio is generated with ffmpeg (sine tones and noise); no artist music is used. See [tests/fixtures/README.md](tests/fixtures/README.md).
- Live API tests never run by default.
- Each model service has its own pytest tests in `services/<name>/tests`.

## Layout

| Path | What it holds |
|---|---|
| `cmd/reporter/` | `main.go`: configuration, provider registration, health server, consumer |
| `cmd/` | `Dockerfile` of the `air` image, `.env.example`, and the scripts: `lib.sh` (shared by the build and push scripts), `services/` (one push script per model image and `index.sh` with the progress), `build.sh`, `push.sh`, `run.sh`, `services.sh`, `deploy.sh`, `job.sh`, `test.sh` |
| `client/` | `NewJob`: a job for either public Go client |
| `client/nats/` | The public Go client over NATS: send a job, subscribe to the parts of the reports and to the progress, all in the `models` types |
| `client/grpc/` | The public Go client over gRPC: one call, the whole report |
| `proto/` | `air.proto` and the gRPC code generated from it (`make proto`) |
| `models/` | The public contract: job, options, report and its parts, provider result, technical, music, summary, lyrics, embeddings, fingerprints, similarity, cost, usage |
| `internal/config` | Every environment key, Docker secrets via `KEY_FILE`, validation |
| `internal/grpc` | The gRPC server: token, job slots, the pipeline in process, shutdown |
| `internal/nats` | JetStream consumer: ack after a confirmed publish, `InProgress`, backoff with jitter, payload limit, progress events |
| `internal/storage` | NATS KV job locks and async ids, Object Store for paid provider results and reports |
| `internal/jobs` | One job: validate, download, probe, plan, run, aggregate, assemble, clean up |
| `internal/providers` | Provider interface, registry, profiles, runner (stages, budget, reuse, async), HTTP client |
| `internal/providers/*` | One package per external API; `local/` holds ffmpeg, chromaprint and the adapters of the model services |
| `internal/aggregate` | Merges provider results into the technical, music, lyrics, structure and similarity blocks; builds the compact summary input |
| `internal/audio` | ffprobe, the loudness, peak, silence, stereo and DC measurements, derived files (made once, shared), the condensed version of a track from a cut list |
| `internal/downloader`, `internal/security` | The download of the source file; redaction of secrets and presigned URLs |
| `internal/pricing` | Prices from `config/pricing.json`, cost of usage, atomic budget reservations |
| `internal/embeddings`, `internal/similarity`, `internal/schema` | Vector checks; artist and track dedupe; JSON Schema validator |
| `internal/genres` | The genre reference of the summary (`prompts/refgenres.txt`) |
| `internal/health`, `internal/metrics`, `internal/logx` | `/health`, `/ready`, `/providers`, `/metrics`; Prometheus counters; redacting slog |
| `internal/web` | The check page and its API |
| `services/<name>/` | One local model each: Python server, Dockerfile, Go client (`client/`), command line tool (`cmd/`), README |
| `config/` | `profiles.json`, `pricing.json` |
| `prompts/` | `music_reporter.md` (summary system prompt), `audio_analysis.md`, `refgenres.txt` (the genre reference of the summary), tag vocabularies (`genres.json` …) |
| `schemas/` | `job.json`, `result.json`, `part.json`, `music_summary.json`, `audio_analysis.json`, `provider_result.json` |
| `docker-compose.yml`, `docker-compose.gpu.yml` | NATS, `air` and the model services; the GPU override |

Adding a provider is one package and one `Register` line: see [Writing a provider](PROVIDERS.md#writing-a-provider).

## Licences

[LICENSES.md](LICENSES.md) lists the third-party components, models and weights AIR uses and what each licence means for commercial use. [PROVIDERS.md](PROVIDERS.md) covers the state and the terms of the external APIs.

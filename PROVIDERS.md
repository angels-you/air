# Providers

Each provider is a package that implements `providers.Provider`. One `Register` line in `cmd/reporter/main.go` adds it, and nothing else changes. Providers can also declare how they run, their availability, cost, async flow and health through the optional `Describer`, `Checker`, `Estimator`, `Async` and `HealthChecker` interfaces.

A provider runs for a job only when all of these hold, in this order:

1. **The environment enables it**: `<NAME>_ENABLED=true`. Every provider except ffmpeg, chromaprint, librosa, the OpenAI summary and OpenAI embeddings is off by default.
2. **`Check()` passes**: the keys, model and endpoint are set, and the local model service answers. A failed check makes the provider `unavailable`.
3. **The policy record in `config/providers.json` allows it.** Every check below is skipped or refused, and AIR never assumes a flag:

   | Check | Result when it fails |
   |---|---|
   | `enabled: true` | refused: `disabled` |
   | The adapter is verified, or `ALLOW_UNVERIFIED_PROVIDERS=true` | refused: `integration_unverified` |
   | With `COMMERCIAL_MODE=true`: `commercial_allowed: true` and a `verified_at` date | skipped |
   | Audio or data leaves Music Angels and `NO_TRAINING_REQUIRED=true`: `no_training: true` | skipped |
   | The job has `unreleased: true` and the provider receives audio: `unreleased_allowed: true` | skipped |
4. **The profile or `options.providers` includes it**, the job's capability flags want it, and `options.exclude` does not name it.
5. **The budget allows it**: its estimated cost fits the job budget, and in strict mode its price is in `config/pricing.json`.

Raw provider answers go into a report only when the job sets `options.raw`, `RAW_RESULTS=true` and the provider's `raw_allowed: true`.

## Approving a provider

Before you approve a provider, read its current terms. Then edit `config/providers.json` (mounted at `/etc/reporter/config/providers.json` in the image) and set the fields:

```json
"gemini": {
  "enabled": true,
  "commercial_allowed": true,
  "no_training": true,
  "unreleased_allowed": false,
  "retention_days": 55,
  "remote_deletion_supported": false,
  "raw_allowed": false,
  "license": "",
  "terms_url": "https://ai.google.dev/gemini-api/terms",
  "verified_at": "2026-12-03",
  "verified_by": "name of the reviewer",
  "notes": "paid tier only: prompts not used for product improvement"
}
```

The values above illustrate the format only; set them from what you verified. Check all of these:

- the licence of the source code;
- the licence of the model, and separately the licence of the weights or checkpoint;
- commercial use;
- how long audio and derived data are kept;
- remote deletion;
- the right to store and use the analysis results.

Deleting a remote file is not proof that no derived data is kept.

**Shipped defaults.** ffmpeg, chromaprint and librosa ship approved. They run locally, no data leaves, and only their code licence matters. Check the licences of your builds before production. Everything else ships with `enabled: false` and no verification.

## State of every provider

Status key:

- **ready**: implemented against official documentation, or a local tool AIR controls.
- **unverified**: implemented from public documentation summaries but not yet checked against a live answer. It runs only with `ALLOW_UNVERIFIED_PROVIDERS=true`.
- **unavailable**: always returns `unavailable` because the documentation is not public. These adapters are placeholders, not integrations.

| Provider | Status | Kind | Sends | Capabilities | Notes |
|---|---|---|---|---|---|
| `ffmpeg` | ready | local | nothing | technical | Required. ffprobe facts plus one ffmpeg pass: `ebur128` (integrated/short-term/momentary LUFS, LRA, true and sample peak), `astats` (RMS, DC offset, peak counts, noise floor), `silencedetect` (−60 dB, 0.5 s), `aphasemeter` (stereo correlation). Measured on the original decoded signal, never normalized. Reuses Bee's values when the sha256 matches. |
| `chromaprint` | ready | local | nothing | fingerprint | `fpcalc -json -length 120`. A fingerprint identifies a recording; it is not an embedding. |
| `librosa` | ready | local service `air-librosa` | nothing | tempo, harmony | BPM with half/double-time refinement and tempo candidates, beats, key (Krumhansl–Schmuckler) with candidates, spectral, MFCC, chroma and tonnetz aggregates, band energies, onset and pulse descriptors. Frame arrays never inline. No weights. |
| `clap` | ready | local service `air-clap` | nothing | audio embedding, genre, mood, instruments, vocals | `laion/larger_clap_music_and_speech` (pinned revision): 10 s windows, 512-d embedding = L2-normalized mean, zero-shot scores over `prompts/*.json` (genres, moods, instruments, vocals, activities, eras). Scores are cosine similarities, not probabilities, and cannot tell whether a track has vocals. `laion/larger_clap_music` on the Hub holds untrained weights and is refused. |
| `demucs` | ready | local service `air-demucs` | nothing | separation, vocals | `htdemucs` stems in the job folder only (never kept), per-stem energy, peak and RMS, vocal presence and vocal segments. Feeds Whisper and All-In-One. About 1× real time on 6 CPU cores. |
| `whisper` | ready | local service `air-whisper` | nothing | lyrics | faster-whisper on the vocals stem (falls back to the mix), language with probability, lines with timestamps, word confidence, a hallucination guard that drops repeated and low-confidence lines. Empty when nothing is recognized; never invents lines. `small` is the default; `large-v3-turbo` reads lyrics better and needs more memory. |
| `essentia` | ready (linux/amd64 only) | local service `air-essentia` | nothing | tempo, harmony, genre, mood, audio embedding | RhythmExtractor2013, key, chord vocabulary, dissonance, danceability, plus the MTG heads: Discogs400 genres, Jamendo genres, instruments, moods and themes, mood, danceability, voice/instrumental classifiers, arousal/valence regressions, and two embeddings (Discogs-EffNet 1280-d, MSD-MusiCNN 200-d). Classifier scores go to `music.sources` and are never merged with the 0..1 catalog features. Wheels exist for x86_64 only: on arm64 the image runs emulated. AGPL-3.0 code and CC BY-NC-SA 4.0 models. |
| `allinone` | ready | local service `air-allinone` | nothing | structure, tempo | `harmonix-all`: beats, downbeats, time signature, sections (intro, verse, chorus, bridge, inst, outro) with confidence. Reuses the Demucs stems when they exist. Memory grows with the length (about 0.6 GB + 11 MB per second): tracks over `ALLINONE_MAX_SECONDS` (600) are `skipped`, not failed. |
| `musicnn` | ready | local service `air-musicnn` | nothing | genre, mood, audio embedding | MSD and MTT taggers (50 tags each) and two 200-d embeddings. |
| `mert` | ready | local service `air-mert` | nothing | audio embedding | `m-a-p/MERT-v1-95M` (pinned revision): 768-d embedding, 5 s windows, layer mean. Weights are CC BY-NC 4.0: non-commercial. |
| `muq` | ready | local service `air-muq` | nothing | audio embedding, genre, mood | MuQ embedding and MuQ-MuLan audio/text space with zero-shot tags over `prompts/*.json`. About 8 GB of memory. Weights are CC BY-NC 4.0: non-commercial. |
| `panns` | ready | local service `air-panns` | nothing | instruments, genre, audio embedding | CNN14 on AudioSet: 527 classes grouped into instruments, genres, moods and vocals, a tag timeline, a 2048-d embedding. Sigmoid scores. |
| `basicpitch` | ready | local service `air-basicpitch` | nothing | harmony | Note transcription: note count and density, pitch range and register, pitch-class histogram, polyphony, a key estimate from the notes. The MIDI stays an artifact of the job. |
| `qwen_local` | unverified | local (GPU container) | nothing | genre, mood, vocals, description | OpenAI-compatible chat endpoint of your inference server |
| `openai_summary` | ready | api | data (no audio) | description, genre, mood, similar (style inference) | Required for a music report. Responses API, `store: false`, Structured Outputs `strict` with `schemas/music_summary.json`. A refusal, incomplete answer or schema violation is a failure, never a partial summary. |
| `openai_embeddings` | ready | api | data | text embedding | Description, mood, search text and lyrics in one request; `dimensions` only for `text-embedding-3*`; vectors checked for length, NaN and Infinity |
| `openai_transcribe` | ready | api | audio | lyrics | Audio Transcriptions API. `gpt-transcribe` returns text and languages; `whisper-1` adds segments (`verbose_json`). Input is the vocals stem when Demucs ran. |
| `openai_audio` | ready | api | audio (clip ≤ `OPENAI_AUDIO_MAX_DURATION`) | genre, mood, instruments, vocals, description | Chat Completions with `input_audio` (wav/mp3). The Responses API takes no audio input. The answer is validated against `schemas/audio_analysis.json`. Never used for measurements. |
| `gemini` | unverified | api | audio clip | genre, mood, instruments, vocals, description, lyrics | `generateContent` with inline audio and `responseJsonSchema`. Only paid-tier keys keep prompts out of Google's product improvement, so record that in the policy. |
| `qwen` | unverified | api | audio clip | genre, mood, instruments, vocals, description | Alibaba Model Studio, OpenAI-compatible mode, streaming |
| `reccobeats` | unverified | api | 30 s mp3 clip | tempo, mood | `POST /v1/analysis/audio-features`. The API analyzes 30 s, so the report records the window. |
| `musicbrainz` | unverified | api (free) | metadata | metadata | ISRC lookup, else a scored search (≥ 90). 1 request/s; needs `MUSICBRAINZ_CONTACT` in the User-Agent. |
| `lastfm` | unverified | api (free) | metadata | similar artists, similar tracks, genre | `artist.getsimilar`, `track.getsimilar`, `track.gettoptags`. Non-commercial terms unless you have an agreement. |
| `audd` | unverified | api | 20 s clip | recognition | Released music only; unreleased jobs need `unreleased_allowed` |
| `acrcloud` | unverified | api | 12 s clip | recognition | Identification API (HMAC-SHA1 signature) |
| `cyanite` | unavailable | api | — | genre, mood, instruments, tempo, similar | The adapter is not written; the docs need an account. Planned as async (`providers.Async`). |
| `bridge` | unavailable | api | — | genre, mood | No public API documentation |
| `musimap` | unavailable | api | — | mood, genre | Documentation under contract |
| `aims` | unavailable | api | — | similar tracks | Documentation under contract |
| `musicatlas` | unavailable | api | — | similar artists and tracks | No public API documentation found |
| `tracktag` | unavailable | api | — | genre, mood | No public API documentation found |

### Local model services

Each local model is an HTTP service in `services/<name>/` (Python server, Dockerfile, Go client in `services/<name>/client`, a command line tool in `services/<name>/cmd`) with its own README. AIR reaches it through the adapter `internal/providers/local/<name>.go`, set by `<NAME>_ENABLED`, `<NAME>_URL`, `<NAME>_API_KEY`, `<NAME>_MODEL`, `<NAME>_DEVICE` and `<NAME>_TIMEOUT`. A service that does not answer its readiness route makes the provider `unavailable`; it never fails the job.

All eleven ran on real tracks, natively and in Docker (linux/arm64; Essentia as linux/amd64), and together through AIR. Not yet run: the linux/amd64 builds of the other ten, GPU images, tracks longer than about six minutes.

## Writing a provider

1. Create `internal/providers/<name>/`. Give it a `Config` struct with `env` tags and `Defaults()`, and a constructor that takes the config and a `providers.HTTPObserver`.
2. Implement `Name`, `Version`, `Enabled`, `Capabilities` and `Analyze`. Then add the optional interfaces you need:
   - `Info()` declares the kind, stage, audio specs, `SendsAudio`/`SendsData`, `Verified`, `Free` and `Timeout`. Set `Verified: true` only after checking the request and response shapes against the official docs.
   - `Check()` reports missing keys.
   - `Estimate()` returns the usage the price needs.
   - `Submit`, `Poll`, `Cancel` and `PollInterval` make the provider async: the external id is kept in KV and resumed after a crash.
3. Use `providers.Client` for HTTP. It brings rate limits, retries with jitter, `Retry-After`, and no retry of an ambiguous billable call. Get audio from `req.Prep.Get(ctx, spec)`, which makes each file once and shares it. Never read `req.Job.URL`.
4. Map the answer to `models.ProviderResult`: `Features` for scalars, `Out` for typed blocks, `Usage` for pricing. Mark similarity entries with their real `method`. Never invent scores, ids or fields.
5. Add the config to `internal/config`, a line to `cmd/.env.example`, a policy record to `config/providers.json` (disabled), a price entry to `config/pricing.json` (null), the provider to any profiles that need it, and a mock HTTP test.

# Providers

Each provider is a package that implements `providers.Provider`. One `Register` line in `cmd/reporter/main.go` adds it, and nothing else changes. Providers can also declare how they run, their availability, cost, async flow and health through the optional `Describer`, `Checker`, `Estimator`, `Async` and `HealthChecker` interfaces.

A provider runs for a job only when all of these hold, in this order:

1. **The environment enables it**: `<NAME>_ENABLED=true`. Every provider except ffmpeg, chromaprint, librosa, the OpenAI summary and OpenAI lyrics lookup is off by default.
2. **`Check()` passes**: the keys, model and endpoint are set, and the local model service answers. A failed check makes the provider `unavailable`.
3. **The profile or `options.providers` includes it**, the job's capability flags want it, and `options.exclude` does not name it.
4. **The budget allows it**: its estimated cost fits the job budget, and in strict mode its price is in `config/pricing.json` or supplied by `RUNPOD_ESTIMATE_USD` for Runpod CLAP.

There is no approval list: a provider you enable runs. AIR does not check a provider's terms, so before you enable one that receives audio or data, read them yourself:

- the licence of the source code;
- the licence of the model, and separately the licence of the weights or checkpoint;
- commercial use;
- training on the data you send;
- whether unreleased music may be sent;
- how long audio and derived data are kept, and remote deletion;
- the right to store and use the analysis results.

Deleting a remote file is not proof that no derived data is kept.

Raw provider answers go into a report only when the job sets `options.debug` and `options.raw` (they appear at `debug.providers.<name>.raw`) and `RAW_RESULTS=true`.

## State of every provider

Status key:

- **ready**: implemented against official documentation, or a local tool AIR controls.
- **unverified**: implemented from public documentation summaries but not yet checked against a live answer. It runs like any other enabled provider; treat its results with care.
- **unavailable**: always returns `unavailable` because the documentation is not public. These adapters are placeholders, not integrations.

| Provider | Status | Kind | Sends | Capabilities | Notes |
|---|---|---|---|---|---|
| `ffmpeg` | ready | local | nothing | technical | Required. ffprobe facts plus one ffmpeg pass: `ebur128` (integrated/short-term/momentary LUFS, LRA, true and sample peak), `astats` (RMS, DC offset, peak counts, noise floor), `silencedetect` (−60 dB, 0.5 s), `aphasemeter` (stereo correlation). Measured on the original decoded signal, never normalized. Reuses Bee's values when the sha256 matches. |
| `chromaprint` | ready | local | nothing | fingerprint | `fpcalc -json -length 120`. A fingerprint identifies a recording; it is not an embedding. |
| `librosa` | ready | local service `air-librosa` | nothing | tempo, harmony | BPM with half/double-time refinement and tempo candidates, beats, key (Krumhansl–Schmuckler) with candidates, spectral, MFCC, chroma and tonnetz aggregates, band energies, onset and pulse descriptors. Frame arrays never inline. No weights. |
| `clap` | ready | local service `air-clap` or [Runpod GPU](docs/runpod/plan.md) | local stays private, Runpod receives prepared MP3 and dictionaries | audio embedding, genre, mood, instruments, vocals | `laion/larger_clap_music_and_speech` (pinned revision): 10 s windows, 512-d embedding = L2-normalized mean, zero-shot scores over `prompts/*.json` (genres, moods, instruments, vocals, activities, eras). Scores are cosine similarities, not probabilities, and cannot tell whether a track has vocals. `laion/larger_clap_music` on the Hub holds untrained weights and is refused. |
| `runpod_bundle` | evaluation | [Runpod GPU](docs/runpod/bundle.md) | full stereo MP3 and CLAP dictionaries | audio embedding, tags, stem energy, tempo, structure, lyrics | Explicit `runpod_bundle` profile or `full` with `RUNPOD_BUNDLE_FULL=true`. Check Harmonix weight licensing before commercial use. |
| `demucs` | ready | local service `air-demucs` | nothing | separation, vocals | `htdemucs` stems in the job folder only (never kept), per-stem energy, peak and RMS, vocal presence and vocal segments. Feeds Whisper and All-In-One. About 1× real time on 6 CPU cores. |
| `whisper` | ready | local service `air-whisper` | nothing | lyrics | faster-whisper. `WHISPER_MODE=language` (the default): the language of the vocals from the three loudest 30 s windows, seconds per track, no text; `lyrics` then carries the language with `available: false`. Skipped on tracks without a voice (Demucs, or the voice/instrumental classifier of Essentia from `WHISPER_INSTRUMENTAL_SKIP`); no answer under a mean probability of 0.5. `WHISPER_MODE=transcribe`: the lyrics from the vocals stem (falls back to the mix), lines with timestamps, word confidence, a hallucination guard that drops repeated and low-confidence lines; never invents lines. The image holds one model: `base` by default (for the language); build it with `small` or `large-v3-turbo` for lyrics. |
| `essentia` | ready (linux/amd64 only) | local service `air-essentia` | nothing | tempo, harmony, genre, mood, audio embedding | RhythmExtractor2013, key, chord vocabulary, dissonance, danceability, plus the MTG heads: Discogs400 genres, Jamendo genres, instruments, moods and themes, mood, danceability, voice/instrumental classifiers, arousal/valence regressions, and two embeddings (Discogs-EffNet 1280-d, MSD-MusiCNN 200-d). Classifier scores go to `music.sources` and are never merged with the 0..1 catalog features. Wheels exist for x86_64 only: on arm64 the image runs emulated. AGPL-3.0 code and CC BY-NC-SA 4.0 models. |
| `allinone` | ready | local service `air-allinone` | nothing | structure, tempo | `harmonix-all`: beats, downbeats, time signature, sections (intro, verse, chorus, pre, bridge, instrumental, solo, break, outro, silence) with confidence. Reuses the Demucs stems when they exist. Memory grows with the length (about 0.6 GB + 11 MB per second): tracks over `ALLINONE_MAX_SECONDS` (600) are `skipped`, not failed. |
| `songformer` | ready (CPU; GPU not run) | local service `air-songformer` | nothing | structure | SongFormer: sections (intro, verse, pre, chorus, bridge, instrumental, outro, silence) with a model score. Reads the whole track at 24 kHz mono, needs no stems, so it does not wait for Demucs; memory does not grow with the length. On a CPU in Docker it takes about as long as the track (the same as `allinone` with its own separation); `SONGFORMER_WINDOW_SECONDS=30` in the container halves that with coarser labels; the speed its authors report is for a GPU. The first choice for `structure` and for the chorus clip of the audio providers; beats and downbeats still come from `allinone` or `librosa`. It reads MuQ, whose weights are CC BY-NC 4.0: non-commercial. |
| `musicnn` | ready | local service `air-musicnn` | nothing | genre, mood, audio embedding | MSD and MTT taggers (50 tags each) and two 200-d embeddings. |
| `mert` | ready | local service `air-mert` | nothing | audio embedding | `m-a-p/MERT-v1-95M` (pinned revision): 768-d embedding, 5 s windows, layer mean. Weights are CC BY-NC 4.0: non-commercial. |
| `muq` | ready | local service `air-muq` | nothing | audio embedding, genre, mood | MuQ embedding and MuQ-MuLan audio/text space with zero-shot tags over `prompts/*.json`. About 8 GB of memory. Weights are CC BY-NC 4.0: non-commercial. |
| `panns` | ready | local service `air-panns` | nothing | instruments, genre, audio embedding | CNN14 on AudioSet: 527 classes grouped into instruments, genres, moods and vocals, a tag timeline, a 2048-d embedding. Sigmoid scores. |
| `basicpitch` | ready | local service `air-basicpitch` | nothing | harmony | Note transcription: note count and density, pitch range and register, pitch-class histogram, polyphony, a key estimate from the notes. The MIDI stays an artifact of the job. |
| `condense` | ready (tested against a fake service; not yet run in a whole AIR job) | local service `air-condense` | nothing | condense | Not an analyzer of the report: it finds the parts of the 22050 Hz mono mix that repeat and answers the cut list of a version where each sounds once (segments with a rank, groups of repeats). `clap`, `mert`, `muq`, `musicnn`, `panns`, `whisper` (language mode), `openai_audio`, `gemini`, `qwen` and `qwen_local` then read that version (`CONDENSE_PROVIDERS`), cut by AIR from the original. Tracks under `CONDENSE_MIN_DURATION` are `skipped`; a cut that keeps 90 % or more is not used. No weights. |
| `qwen_local` | unverified | local (GPU container) | nothing | genre, mood, vocals, description | OpenAI-compatible chat endpoint of your inference server |
| `openai_lyrics` | tested with a mock API | api | selected lyrics only | recognition | Waits for all planned sources of lyrics. A separate Responses call uses `prompts/lyrics_recognition.md` and `schemas/lyrics_recognition.json`. Returns artist and title candidates marked `lyrics_inference`. |
| `openai_summary` | ready | api | data (no audio) | description, genre, mood, similar (style inference) | Required for a music report. Responses API, `store: false`, Structured Outputs `strict` with `schemas/music_summary.json`. A refusal, incomplete answer or schema violation is a failure, never a partial summary. |
| `openai_embeddings` | ready | api | data | text embedding | Off by default: the vectors are of generated text, not of the audio, and are not published in any part, only shown on the check page. Description, mood, search text and lyrics in one request; `dimensions` only for `text-embedding-3*`; vectors checked for length, NaN and Infinity |
| `openai_transcribe` | ready | api | audio | lyrics | Audio Transcriptions API. `gpt-transcribe` returns text and languages; `whisper-1` adds segments (`verbose_json`). Input is the vocals stem when Demucs ran. |
| `openai_audio` | ready | api | audio (clip ≤ `OPENAI_AUDIO_MAX_DURATION`) | genre, mood, instruments, vocals, description | Chat Completions with `input_audio` (wav/mp3). The Responses API takes no audio input. The answer is validated against `schemas/audio_analysis.json`. Never used for measurements. |
| `gemini` | unverified | api | audio clip | genre, mood, instruments, vocals, description, lyrics | `generateContent` with inline audio and `responseJsonSchema`. Only paid-tier keys keep prompts out of Google's product improvement, so use a paid-tier key. |
| `qwen` | unverified | api | audio clip | genre, mood, instruments, vocals, description | Alibaba Model Studio, OpenAI-compatible mode, streaming |
| `reccobeats` | unverified | api | 30 s mp3 clip | tempo, mood | `POST /v1/analysis/audio-features`. The API analyzes 30 s, so the report records the window. |
| `musicbrainz` | unverified | api (free) | metadata | metadata | ISRC lookup, else a scored search (≥ 90). 1 request/s; needs `MUSICBRAINZ_CONTACT` in the User-Agent. |
| `lastfm` | unverified | api (free) | metadata | similar artists, similar tracks, genre | `artist.getsimilar`, `track.getsimilar`, `track.gettoptags`. Non-commercial terms unless you have an agreement. |
| `audd` | unverified | api | 20 s clip | recognition | Meant for released music: a clip of the track is uploaded |
| `acrcloud` | unverified | api | 12 s clip | recognition | Identification API (HMAC-SHA1 signature) |
| `cyanite` | unavailable | api | — | genre, mood, instruments, tempo, similar | The adapter is not written; the docs need an account. Planned as async (`providers.Async`). |
| `bridge` | unavailable | api | — | genre, mood | No public API documentation |
| `musimap` | unavailable | api | — | mood, genre | Documentation under contract |
| `aims` | unavailable | api | — | similar tracks | Documentation under contract |
| `musicatlas` | unavailable | api | — | similar artists and tracks | No public API documentation found |
| `tracktag` | unavailable | api | — | genre, mood | No public API documentation found |

### Local model services

Each local model is an HTTP service in `services/<name>/` (Python server, Dockerfile, Go client in `services/<name>/client`, a command line tool in `services/<name>/cmd`) with its own README. AIR reaches it through the adapter `internal/providers/local/<name>.go`, set by `<NAME>_ENABLED`, `<NAME>_URL`, `<NAME>_API_KEY`, `<NAME>_MODEL`, `<NAME>_DEVICE` and `<NAME>_TIMEOUT`. A service that does not answer its readiness route makes the provider `unavailable`; it never fails the job.

All eleven ran on real tracks, natively and in Docker (linux/arm64; Essentia as linux/amd64), and together through AIR. Not yet run: the linux/amd64 builds of the other ten, GPU images, tracks longer than about six minutes. `songformer`, the twelfth, ran on real tracks natively and in Docker (linux/arm64) through its API; not yet through a whole AIR job. `condense`, the thirteenth, has its adapter and the cutting tested (a fake service, generated audio); it has not yet run through a whole AIR job.

### Structure interface

The services that find the sections of a track speak one interface, [services/structure](services/structure/structure.go): `POST /v1/structure` with the raw bytes of an audio file answers

```json
{
  "provider": "songformer",
  "duration": 190.5,
  "segments": [
    {"start": 0, "end": 14, "label": "intro"},
    {"start": 14, "end": 42, "label": "verse"},
    {"start": 42, "end": 70, "label": "chorus"}
  ]
}
```

Times are seconds; the segments are in order and do not overlap. The labels are the section types of [models/section](models/section/list.go): `intro`, `verse`, `pre`, `chorus`, `bridge`, `instrumental`, `solo`, `break`, `outro`, `silence`, `unknown`. The names models use are translated on the way in (`inst` → `instrumental`, `pre-chorus` → `pre`, `start` and `end` of All-In-One → `silence`), anything else becomes `unknown`, so `structure` of the report holds these types only, whichever provider it came from. A service may add `confidence` to a segment and `model`, `version`, `device`, `processing_ms` to the answer. `GET /readyz` is 200 when the model is loaded; errors are `{"error": {"code", "message"}}`.

In Go this is `structure.Recognizer` (`Structure(ctx, path) (*structure.Result, error)`). `structure.Client` implements it for any service with the HTTP interface, and `local.NewStructure(name, cfg, spec, recognizer, ready)` makes a provider of any recognizer: `songformer` is exactly that (`local.NewSongFormer`). A model with its own API joins by implementing the method, as `services/allinone/client` does over `/v1/analyze`. To add another structure model: a service with `/v1/structure`, one `NewStructure` line in `cmd/reporter/main.go`, its name in `structureOrder` of `internal/aggregate` and in `providers.StructureProviders`.

## Writing a provider

1. Create `internal/providers/<name>/`. Give it a `Config` struct with `env` tags and `Defaults()`, and a constructor that takes the config and a `providers.HTTPObserver`.
2. Implement `Name`, `Version`, `Enabled`, `Capabilities` and `Analyze`. Then add the optional interfaces you need:
   - `Info()` declares the kind, stage, audio specs, `SendsAudio`/`SendsData`, `Verified`, `Free` and `Timeout`. Set `Verified: true` only after checking the request and response shapes against the official docs.
   - `Check()` reports missing keys.
   - `Estimate()` returns the usage the price needs.
   - `Submit`, `Poll`, `Cancel` and `PollInterval` make the provider async: the external id is kept in KV and resumed after a crash.
3. Use `providers.Client` for HTTP. It brings rate limits, retries with jitter, `Retry-After`, and no retry of an ambiguous billable call. Get audio from `req.Prep.Get(ctx, spec)`, which makes each file once and shares it. Never read `req.Job.URL`. A provider that only needs to know what the track sounds like can read the condensed version: name `providers.Condense` in `Info().After`, ask `providers.Condensed(ctx, req, name, spec, limit)` first and fall back to `req.Prep.Get` when it returns nil (no cut, or the provider is not in `CONDENSE_PROVIDERS`); set the result `Segments` from `file.Analyzed(label)`, and map any time of the answer back with `file.Source` or `file.Span`, since times in the report are times of the track.
4. Map the answer to `models.ProviderResult`: `Features` for scalars, `Out` for typed blocks, `Usage` for pricing. Mark similarity entries with their real `method`. Never invent scores, ids or fields.
5. Add the config to `internal/config`, a line to `cmd/.env.example`, a price entry to `config/pricing.json` (null), the provider to any profiles that need it, and a mock HTTP test.

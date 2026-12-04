# Basic Pitch HTTP service + Go client

Self-hosted polyphonic note transcription for AIR: the notes of a track (start, end, MIDI pitch, amplitude, pitch bends), a MIDI file and aggregated note statistics for melody and harmony analysis. It runs Spotify [Basic Pitch](https://github.com/spotify/basic-pitch) 0.4.0 (ICASSP 2022 model) on ONNX Runtime, CPU only. No training, no third-party API, nothing is stored: the upload lives in a temporary folder for the time of the request.

The model (`nmp.onnx`, 230 KB) ships inside the `basic-pitch` wheel. Nothing is downloaded at runtime or at start; the container works without network access.

## Quick start

```sh
docker compose up --build -d
curl -fsS http://127.0.0.1:18111/readyz
sh tests/smoke.sh                      # a sine C major scale must come back as C4..C5
go run ./cmd/basicpitch -file song.wav -midi song.mid -notes song.notes.json
```

The container listens on 8080 (other containers: `http://air-basicpitch:8080`); Compose publishes it on `127.0.0.1:18111` only. Keep it on a private network, set `BASICPITCH_API_KEY` when it is reachable by anything but AIR.

Platforms: linux/amd64 and linux/arm64 (all pinned dependencies have wheels for both with Python 3.11). There is no GPU variant: the model is tiny, a 5 minute track takes 3–8 s on 4 CPU threads. Measured natively on a shared Apple Silicon machine: 3–8 s and about 0.5 GB RSS for 3.5–5.5 minute tracks, 114 s and 1.1 GB for a 28 minute file (note creation grows faster than the length). Compose limits the container to 3 GB.

The image was built and run for linux/arm64 (1.14 GB): read-only root, tmpfs `/tmp`, all capabilities dropped, uid 10001, healthy about 8 s after start, 13–35 s per 3.5–5.5 minute track on a shared Docker VM with 4 CPUs, peak about 0.7 GB, notes and MIDI byte-identical to the native run, and a run with `--network none` works. linux/amd64 was not built.

The Linux wheel of onnxruntime 1.32 contains a telemetry client. The image sets `ORT_DISABLE_TELEMETRY=1` and the service calls `onnxruntime.disable_telemetry_events()` before it opens the model; keep both, and keep the container on a network without egress.

## Why ONNX and `--no-deps`

`basic-pitch` 0.4.0 supports TensorFlow, CoreML, TFLite and ONNX and picks the first one installed. Its package metadata asks for `tensorflow<2.15.1` on Linux with Python 3.11 (and CoreML on macOS), which is a ~1.5 GB dependency the inference does not need. The image therefore installs `basic-pitch` with `--no-deps` plus the libraries its inference code really imports (`requirements.txt`) and `onnxruntime`; the service opens `saved_models/icassp_2022/nmp.onnx` itself with the tensor names `basic_pitch.inference.Model` uses. Windowing, unwrapping and note creation are the upstream functions (`window_audio_file`, `unwrap_output`, `note_creation.model_output_to_notes`); only the batching of the 2 s windows is ours. The notes were checked to be identical to upstream `basic_pitch.inference.predict` on a real track.

Python: the package declares 3.8–3.11. Use 3.11; newer versions are not declared by this release.

## API

| Method | Path | Description |
|---|---|---|
| GET | /healthz | Liveness |
| GET | /readyz | Model loaded (no API key needed) |
| GET | /v1/model | Model, runtime and limits |
| POST | /v1/transcribe | Raw audio in, notes + MIDI + statistics out |

`POST /v1/transcribe` takes the raw bytes of the file (not multipart) with `Content-Type: application/octet-stream`. FFmpeg decodes the first audio stream to mono 22050 Hz, so any format works; AIR sends 22050 Hz mono WAV. With an API key send `Authorization: Bearer KEY`.

| Query | Default | Description |
|---|---|---|
| onset_threshold | 0.5 | Minimum onset activation of a note (0..1) |
| frame_threshold | 0.3 | Minimum frame activation to keep a note sounding (0..1) |
| minimum_note_ms | 127.7 | Shortest note |
| minimum_frequency, maximum_frequency | none | Limit the notes to a range in Hz |
| melodia_trick | true | Upstream post-processing that recovers notes without a clear onset |
| multiple_pitch_bends | false | Pitch bends of overlapping notes in the MIDI (one MIDI instrument per pitch) |
| notes | true | Return the note list |
| bends | false | Pitch bends of every note in the note list |
| midi | true | Return the MIDI file as `midi_base64` |

Answer (real values of a 213 s pop track, note list cut):

```json
{
  "model": "basic-pitch-icassp-2022", "version": "0.4.0", "backend": "onnx", "runtime": "onnxruntime 1.32.0",
  "sample_rate": 22050, "duration": 213.333, "elapsed_ms": 3516,
  "params": {"onset_threshold": 0.5, "frame_threshold": 0.3, "minimum_note_ms": 127.7, "minimum_frequency": null,
             "maximum_frequency": null, "melodia_trick": true, "multiple_pitch_bends": false},
  "pitch_classes": ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"],
  "stats": {
    "note_count": 1250, "notes_per_second": 5.8594,
    "pitch_min_midi": 27, "pitch_max_midi": 67, "pitch_min_note": "D#1", "pitch_max_note": "G4", "pitch_range_semitones": 40,
    "pitch_mean_midi": 47.98, "pitch_median_midi": 49, "pitch_std_semitones": 10.52, "pitch_mean_weighted_midi": 48.22,
    "pitch_class_histogram": [0.0007, 0.1988, 0.01, 0.0615, 0.234, 0.0021, 0.1112, 0.0018, 0.1662, 0.0007, 0.0478, 0.1652],
    "pitch_class_top": ["E", "C#", "G#"],
    "register_share": {"low": 0.4254, "mid": 0.5746, "high": 0},
    "note_duration_mean": 0.3115, "note_duration_median": 0.2322, "amplitude_mean": 0.4765,
    "polyphony_mean": 2.172, "polyphony_max": 7, "note_coverage": 0.8403,
    "pitch_bend_share": 0.1544, "pitch_bend_range_mean_semitones": 0.4051,
    "key_estimate": {"key": "E", "scale": "major", "correlation": 0.8159, "second_key": "C#", "second_scale": "minor",
                     "second_correlation": 0.799, "method": "krumhansl_schmuckler_on_transcribed_notes"}
  },
  "notes": [{"start": 0.0116, "end": 0.8011, "pitch": 40, "amplitude": 0.6846, "bends": [1, 1, 1, 1]}],
  "midi_base64": "TVRoZAAAAAYAAQAC..."
}
```

What the statistics mean:

- Times are seconds of the uploaded file, pitches are MIDI note numbers (21..108, 60 = C4), `amplitude` is the model activation 0..1 (MIDI velocity = round(127·amplitude)).
- `pitch_class_histogram`: 12 shares of the total note time, C first (`pitch_classes` names them), sums to 1.
- `register_share`: share of the note time below C3 (`low`), C3..B4 (`mid`), from C5 (`high`).
- `polyphony_mean`: mean number of notes sounding together while at least one note sounds; `note_coverage`: share of the file with a note sounding.
- `pitch_bend_share`: share of notes whose pitch moves a whole semitone or more inside the note (vibrato, slides). Upstream bends are in thirds of a semitone, carry a constant offset of one bin and flicker by one bin even on steady synthetic tones, so smaller movements are not counted. `pitch_bend_range_mean_semitones` is the mean movement inside a note.
- `key_estimate`: Krumhansl-Schmuckler correlation of the histogram with the 24 Krumhansl-Kessler profiles, only with 24 notes or more. It is a guess from the transcribed notes (`method` says so), not a measured key; `correlation` is a Pearson correlation, not a probability.
- A value that cannot be computed is `null`. A track without notes has `note_count: 0`, every other statistic `null`, an empty note list and no `midi_base64`.
- The MIDI file uses a fixed 120 BPM grid (upstream default) so that its times in seconds are exact; that is not the tempo of the track. One instrument (Electric Piano 1) holds all notes.

Limits of the model: it transcribes the whole mix as if it were one pitched instrument. Drums and noise produce some false low notes, dense mixes lose notes. Use the statistics as descriptors of the transcription, not as measurements of the audio.

Errors are `{"error": {"code": "...", "message": "..."}}`: 400 `invalid_request`/`invalid_audio`, 401 `unauthorized`, 408 `timeout` (upload), 413 `too_large`, 415 `invalid_request`, 422 `invalid_audio` (cannot be decoded, empty, longer than the limit), 429 `busy` (waited `BASICPITCH_QUEUE_TIMEOUT` for the single model slot), 503 `not_ready`, 500 `internal`.

## Settings

| Variable | Default | Description |
|---|---|---|
| BASICPITCH_THREADS | 4 | ONNX Runtime threads |
| BASICPITCH_BATCH | 16 | 2 s windows per model call |
| BASICPITCH_MAX_UPLOAD_MB | 200 | Largest upload |
| BASICPITCH_MAX_AUDIO_SECONDS | 1800 | Longest audio |
| BASICPITCH_DECODE_TIMEOUT | 120 | Seconds for FFmpeg |
| BASICPITCH_QUEUE_TIMEOUT | 300 | Seconds a request waits for the model slot |
| BASICPITCH_UPLOAD_TIMEOUT | 120 | Seconds to receive the body |
| BASICPITCH_API_KEY | empty | Bearer token, empty: no authentication |

One uvicorn worker, one transcription at a time; further requests wait in the queue. Scale with more containers.

## Go client

```go
import basicpitch "github.com/angels-you/air/services/basicpitch/client"

c := basicpitch.New("http://air-basicpitch:8080")
c.APIKey = os.Getenv("BASICPITCH_API_KEY")
r, err := c.TranscribeFile(ctx, "audio_22050_mono.wav", basicpitch.Options{Bends: true})
// r.Stats, r.Notes, r.MIDI (bytes of the MIDI file)
```

Errors of the service are `*basicpitch.Error` with `Status`, `Code`, `Message`. The client has no timeout of its own: use a context deadline or `c.HTTP.Timeout`.

In AIR the adapter is `internal/providers/local/basicpitch.go` (`BASICPITCH_ENABLED`, `BASICPITCH_URL`, `BASICPITCH_API_KEY`, `BASICPITCH_TIMEOUT`). It keeps the statistics as provider features and writes `artifacts/basicpitch_notes.json` and `artifacts/basicpitch.mid` into the job folder (artifacts `notes` and `midi`); nothing large goes inline.

## Tests

```sh
python -m pytest tests            # statistics, no model needed
go test ./client/
sh tests/smoke.sh                 # against a running service
```

Native run without Docker (what was verified, macOS arm64, Python 3.11):

```sh
python3.11 -m venv venv && venv/bin/pip install -r requirements.txt && venv/bin/pip install --no-deps basic-pitch==0.4.0
venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 18111 --workers 1
```

On macOS do not install `coremltools` or TensorFlow next to it: the service always uses ONNX, but the import of `basic_pitch` gets slower and noisier.

## Licences

- basic-pitch code: Apache-2.0 (Copyright 2022 Spotify AB), `LICENSE` and `NOTICE` inside the wheel.
- Model weights: shipped inside the same Apache-2.0 package and repository; upstream publishes no separate licence for them. The model was trained by Spotify on GuitarSet, MAESTRO, MedleyDB, iKala and Slakh, some of which are licensed for non-commercial research only. Whether that matters for commercial use of the weights is a legal question upstream does not answer: have it checked before `commercial_allowed` is set in `config/providers.json`.
- ONNX Runtime: MIT. librosa, resampy: ISC. mir_eval, pretty_midi, mido: MIT. numpy, scipy, scikit-learn, numba: BSD. FFmpeg from Debian (GPL build) is used as a separate program.

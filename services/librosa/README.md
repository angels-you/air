# AIR librosa service

Local CPU-only HTTP service of AIR: tempo, beats, tempo variations, key and scale, chroma, MFCC, spectral descriptors, zero crossing rate, onset strength, harmonic/percussive and rhythm descriptors of one track, computed with [librosa](https://librosa.org/) 1.0.1.

- No model weights, no downloads, no network access at runtime. Nothing is trained and nothing is stored: the upload lives in a temporary folder for the time of the request.
- The Go service calls it through `internal/providers/local/librosa.go` with the client of `client/`.
- Frame level arrays never leave the service: values are aggregated over the track; only beat times and coarse curves (at most 61 windows) are returned.

## Run

```bash
docker compose up -d --build
curl http://127.0.0.1:8091/ready
```

Native (what was verified, Python 3.12 is required by librosa 1.0):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
PORT=8091 .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8091 --workers 1
```

`ffmpeg` must be in `PATH` (or `FFMPEG_PATH`).

Go tool (exercises the Go client):

```bash
go run ./services/librosa/cmd/analyze -url http://127.0.0.1:8091 audio_22050_mono.wav > answer.json
```

Tests: `go test ./services/librosa/...` and, in the venv, `python -m pytest tests` (synthetic signals, no music files).

## HTTP API

| Route | Meaning |
|---|---|
| `GET /health` | the process is alive |
| `GET /ready` | 200 after the warm-up (numba kernels compiled), 503 `not_ready` before, 503 `model_unavailable` when the warm-up failed |
| `POST /v1/analyze` | body: raw audio bytes, `Content-Type: application/octet-stream`; any format ffmpeg decodes. AIR sends `audio_22050_mono.wav` |

When `LIBROSA_API_KEY` is set, `POST /v1/analyze` needs `Authorization: Bearer <key>`.

Errors are `{"error": {"code": "...", "message": "..."}}`:

| Status | Code | When |
|---|---|---|
| 400 | `invalid_audio` | empty body |
| 401 | `unauthorized` | bad or missing token |
| 413 | `invalid_audio` | upload larger than `MAX_UPLOAD_BYTES` |
| 415 | `bad_request` | not `application/octet-stream` |
| 422 | `invalid_audio` | ffmpeg cannot decode it, longer than `MAX_AUDIO_SECONDS` |
| 422 | `too_short` | less than 1 second |
| 429 | `busy` | no free slot within `QUEUE_TIMEOUT` (requests wait for a slot first) |
| 503 | `not_ready` / `model_unavailable` | warm-up not finished / failed |
| 504 | `timeout` | ffmpeg decoding timed out |
| 500 | `internal` | anything else |

### Answer

```json
{
  "engine": "librosa", "version": "1.0.1",
  "elapsed_ms": 9000, "audio_seconds": 213.333, "sample_rate": 22050,
  "features": {}, "data": {}, "warnings": []
}
```

The analysis runs on 22050 Hz mono, `n_fft` 2048, hop 512. Unknown values are `null`, never `0` (silence: no tempo, no key, no chroma).

`features` (aggregated over the track):

| Key | Unit | Meaning |
|---|---|---|
| `bpm` | beats/min | tempo: 60 / mean beat interval of the tracked beats (finer than the tempo bins of the estimator) |
| `bpm_tempogram` | beats/min | the tempo bin the beats were tracked with |
| `bpm_default` | beats/min | what `librosa.feature.tempo` picks with its prior around 120 bpm |
| `bpm_refined` | bool | `true` when another candidate replaced `bpm_default` (see Tempo below) |
| `tempo_variation`, `tempo_min`, `tempo_max` | bpm | std, min, max of the tempo per window (`tempo_curve`) |
| `pulse_clarity` | 0..1 | mean normalized autocorrelation of the onset envelope at the lag of `bpm`; not a probability |
| `beats_count` | | number of beats |
| `beat_interval_mean`, `beat_interval_std` | seconds | inter-beat intervals |
| `beat_regularity` | 0..1 | 1 − std/mean of the inter-beat intervals |
| `beat_strength` | | mean onset strength on the beats |
| `onset_count`, `onset_rate` | , 1/s | detected onsets and onsets per second |
| `onset_strength_mean`, `onset_strength_std` | | spectral flux onset envelope |
| `percussive_onset_strength_mean` | | the same of the percussive component |
| `key`, `scale` | | tonic `C`..`B` (sharps) and `major`/`minor` |
| `key_confidence` | 0..1 | Pearson correlation of the mean chroma with the best Krumhansl-Kessler profile, clipped; not a probability |
| `key_margin` | | correlation of the best key minus the second best |
| `key_method` | | `krumhansl_schmuckler` |
| `tuning_cents` | cents, −50..50 | deviation from A440 (`librosa.estimate_tuning` of the harmonic part) |
| `chroma_mean`, `chroma_std` | 12 values, C first | tuning corrected CQT chroma of the harmonic component |
| `tonnetz_mean` | 6 values | tonal centroid |
| `harmonic_ratio`, `percussive_ratio` | 0..1, sum 1 | energy shares of the HPSS components |
| `spectral_centroid_hz`, `spectral_bandwidth_hz`, `spectral_rolloff_hz` (85%) and `*_std_hz` | Hz | mean and std over frames |
| `spectral_flatness`, `spectral_flatness_std` | 0..1 | |
| `spectral_contrast_db` | 7 values, dB | mean per band |
| `zero_crossing_rate`, `zero_crossing_rate_std` | fraction of samples | |
| `band_energy_low`, `band_energy_mid`, `band_energy_high` | 0..1, sum 1 | energy below 250 Hz, 250–4000 Hz, above 4000 Hz (up to 11025 Hz) |
| `mfcc_mean`, `mfcc_std` | 20 values | MFCC of the 128 band mel spectrogram (dB) |
| `rms_mean`, `rms_std` | linear, full scale 1 | frame RMS of the mono mix |
| `rms_db_mean` | dBFS | mean frame RMS, frames below −60 dBFS left out |
| `rms_dynamic_range_db` | dB | 95th minus 10th percentile of the frame RMS |
| `crest_factor_db` | dB | sample peak over RMS of the mono mix |

The level values describe the resampled mono mix: the calibrated loudness (LUFS, true peak) of the report is measured by ffmpeg on the original.

`data`:

| Key | Meaning |
|---|---|
| `beats` | beat times, seconds, 3 decimals |
| `tempo_curve` | `{mean, std, min, max, window_seconds, bpm: [...]}`: 60 / mean beat interval per window; `null` point: fewer than 3 beats there |
| `tempo_candidates` | up to 4 `{bpm, strength}`: peaks of the mean autocorrelation tempogram between 40 and 240 bpm, strongest first |
| `tonal_candidates` | the 5 best `{tonic, scale, correlation}` keys |
| `energy_curve` | `{window_seconds, rms_db: [...]}`: RMS level per window, dBFS; `null`: digital silence |
| `onset_curve` | `{window_seconds, strength: [...]}`: mean onset strength per window |
| `band_edges_hz`, `frames` | the analysis parameters |

Windows of the curves are `max(5 s, duration / 60)` long.

### Tempo

`librosa.feature.tempo` weights the tempogram with a log-normal prior around 120 bpm, which sometimes prefers a weak peak near 120 over the real pulse. The service also tries the tempo without the prior and the strongest tempogram peaks between 60 and 200 bpm: a candidate replaces the default only when its tracked beats are clearly more regular (interval variation below 0.7 of the default's) and at least as strong on the onset envelope. Half and double time are never swapped: the metrical level is the one librosa chose, the other levels are in `tempo_candidates`. `bpm_default` and `bpm_refined` say what happened.

### Key

Krumhansl-Schmuckler on the mean chroma. Relative keys (E major / C# minor) are often close: see `key_margin` and `tonal_candidates`. When major and minor of the same tonic are closer than 0.02, `scale` is `null` with a warning. A silent signal has no tempo, key, chroma or spectral values.

## Environment

| Variable | Default | Meaning |
|---|---:|---|
| `PORT` | 8091 | port of the container |
| `MAX_UPLOAD_BYTES` | 209715200 | largest upload |
| `MAX_AUDIO_SECONDS` | 1800 | longest decoded audio |
| `MAX_CONCURRENT` | 1 | analyses at once; the others wait |
| `QUEUE_TIMEOUT` | 120 | seconds a request waits for a slot before 429 |
| `FFMPEG_PATH`, `FFMPEG_TIMEOUT` | `ffmpeg`, 120 | decoder and its timeout, seconds |
| `LIBROSA_API_KEY` | | optional bearer token |
| `LIBROSA_URL` | `http://localhost:8091` | base url of the Go tool |

AIR side: `LIBROSA_ENABLED`, `LIBROSA_URL`, `LIBROSA_API_KEY`, `LIBROSA_TIMEOUT`.

## Notes

- A cancelled request does not stop the Python computation: the slot is free when the analysis ends.
- Keep the service on a private network: it decodes untrusted audio with ffmpeg (local files only, `-protocol_whitelist file,pipe`).
- Licences: librosa ISC, numba BSD-2, numpy/scipy BSD-3, soundfile BSD-3 (libsndfile LGPL-2.1, dynamically linked), FastAPI MIT, uvicorn BSD-3. ffmpeg of Debian is a GPL build, used as a separate process. No model weights.

## Verification

Verified natively on macOS arm64 (Python 3.12.9, the versions of `requirements.txt`, ffmpeg from PATH), server on 127.0.0.1, files converted to 22050 Hz mono wav and sent with `cmd/analyze` and with the adapter (`TestLibrosaLive`):

| Track | Seconds | Analysis | bpm (default) | Key |
|---|---:|---:|---|---|
| female vocal | 213 | 10 s | 108.0 (107.67) | E major, margin 0.009 to C# minor |
| instrumental | 246 | 11 s | 125.0 (123.05) | G, scale unknown (major = minor) |
| russian female vocal | 338 | 16 s | 83.05 (112.35, refined) | B minor |
| male vocal | 325 | 14 s | 117.9 (117.45) | G minor |
| male vocal + speech | 197 | 9 s | 136.64 (136.0) | D major |
| ai generated | 195 | 8 s | 150.27 (152.0) | F minor |

- About 0.045 s per second of audio on one core; ready about 4 s after the start with a warm numba cache (the first start compiles for some tens of seconds).
- Peak RSS of the process: 0.85 GB for 213 s, 1.26 GB for 338 s: about 0.3 GB plus 3 MB per second of audio. A 30 minute track (`MAX_AUDIO_SECONDS`) would need roughly 6 GB; this was not run. Give the container memory for the longest track you accept times `MAX_CONCURRENT`, or lower `MAX_AUDIO_SECONDS`.
- There is no ground truth for the test tracks: tempo and key were checked for plausibility and consistency (octave related tempogram peaks, beat regularity, relative key candidates), not against annotations.
- Error paths through the Go tool: random bytes -> 422 `invalid_audio`, 0.5 s -> 422 `too_short`, silence -> answer with unknown tempo/key and a warning.
- Docker image (`angelsyou/air-librosa:dev`, linux/arm64, 1.07 GB) built and run with `--memory 2g --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true`, uid 10001: ready 15 s after the start (numba compiles on every start), healthcheck healthy, 17-25 s per track on Docker Desktop, peak 0.78 GB (213 s) to 1.18 GB (338 s). Two of three tracks give answers identical to the native run; on the third only the chroma derived values differ (chroma, tonnetz, key correlation, at most 0.005 absolute; same key). One run with `--network none` gave the same answer as with the network.
- Not verified: linux/amd64, tracks longer than 6 minutes, `MAX_CONCURRENT` above 1.

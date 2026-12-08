# Licences

These are the third-party components AIR uses and what each licence means here. This list is a starting point, not legal advice. Check every licence again before production.

The licence of a model's code, the licence of its weights, and the provider's terms for your data are three separate questions. A permissive code licence says nothing about the weights.

## Go service (`air` image)

| Component | Licence | Use |
|---|---|---|
| github.com/nats-io/nats.go, nkeys, nuid | Apache-2.0 | NATS client |
| github.com/klauspost/compress | Apache-2.0 / BSD-3-Clause / MIT (parts) | Indirect, via nats.go |
| github.com/monopolly/envy | MIT | Environment parsing |
| golang.org/x/text, x/crypto, x/sys | BSD-3-Clause | Unicode normalization; indirect |
| Go standard library | BSD-3-Clause | |
| FFmpeg / FFprobe (Alpine package) | LGPL-2.1-or-later; the Alpine build enables GPL parts, so the binaries are GPL-2.0-or-later | Separate executables called as subprocesses; not linked into AIR. Shipping the image means shipping these binaries, so meet their source-offer terms. |
| Chromaprint / fpcalc (Alpine package) | LGPL-2.1-or-later (the library; check your package) | Separate executable |
| Alpine base libraries | Various (MIT, BSD, LGPL, GPL) | Copied as runtime libraries of the tools above |

## Local model services (`air-<name>` images, `services/<name>/`)

Each local model is its own image. Weights are baked into the image at build time, pinned by revision or checksum, except Essentia, MuQ and SongFormer, whose weights go into a volume once (`cmd/services.sh weights`). An image that contains weights carries the licence of those weights: do not publish an image with non-commercial weights as commercially usable. The README of each service has the sources and the dates the licences were read.

| Service | Code licence | Weights / model licence | Commercial use |
|---|---|---|---|
| `librosa` | ISC (numba BSD-2, numpy/scipy BSD-3, soundfile BSD-3 with LGPL libsndfile) | No weights | Yes |
| `clap` | `transformers` CLAP port, Apache-2.0 (upstream LAION-AI/CLAP is CC0-1.0) | `laion/larger_clap_music_and_speech`: Apache-2.0 per the model card | Check: the weights licence does not cover the rights to the training audio |
| `demucs` | MIT | `htdemucs`: no separate licence from Meta, the repository is MIT | Check |
| `whisper` | faster-whisper MIT, CTranslate2 MIT, Silero VAD MIT | OpenAI Whisper weights MIT; `Systran/faster-whisper-*` conversions MIT (other conversions: check) | Yes for the Systran models |
| `essentia` | **AGPL-3.0** (the server in `services/essentia/app` is AGPL-3.0-only; the Go client is MIT) | MTG models: **CC BY-NC-SA 4.0** | **No** without a licence from MTG. AGPL: users of a modified network service must be offered its source (`SOURCE_URL`). DSP only (`ESSENTIA_MODELS=none`) leaves the AGPL question alone. |
| `allinone` | MIT (`all-in-one-infer`, `demucs-infer`) | `harmonix-*`: the model card says MIT, the fork manifest says CC BY-NC-SA 4.0 | **No** until the author confirms MIT in writing |
| `musicnn` | ISC, checkpoints included | Trained on MagnaTagATune and the Million Song Dataset with last.fm tags | Check the dataset terms |
| `mert` | Apache-2.0 (GitHub code) | `m-a-p/MERT-v1-95M`: **CC BY-NC 4.0** | **No.** The vectors are derived from the weights. |
| `muq` | MIT | MuQ and MuQ-MuLan: **CC BY-NC 4.0** | **No** without a licence from Tencent |
| `songformer` | SongFormer: CC BY 4.0 (the repository licence); MusicFM code MIT; MuQ code MIT | SongFormer checkpoint: CC BY 4.0 (attribution required). It runs on two encoders: MusicFM `pretrained_msd.pt` (MIT) and `OpenMuQ/MuQ-large-msd-iter` (**CC BY-NC 4.0**). Only `config.json` of `facebook/wav2vec2-conformer-rope-large-960h-ft` (Apache-2.0) is used, none of its weights. | **No** without a licence from Tencent for MuQ: the sections are derived from its weights. The weights are not in the image. |
| `panns` | MIT | CC BY 4.0 (Zenodo 3987831, attribution required); trained on AudioSet | Check. The AudioSet ontology used for grouping is CC BY-SA 4.0. |
| `basicpitch` | Apache-2.0 | In the same Apache-2.0 package; some training sets are research-only | Check |
| `condense` | Own code of this repository, on librosa (ISC), numba (BSD-2), numpy/scipy (BSD-3), soundfile (BSD-3 with LGPL libsndfile), FastAPI (MIT) and uvicorn (BSD-3) | No weights | Yes |
| Qwen Omni (local container) | — | The licence of the weights you serve | Check |

The Debian FFmpeg in these images is a GPL build, used as a separate program. PyTorch is BSD-3-Clause, TensorFlow and ONNX Runtime are Apache-2.0 and MIT.

AIR does not check licences: a local model runs whenever `<NAME>_ENABLED=true`. Every model except librosa ships disabled; read the terms before you enable one in a commercial service.

## External APIs

Using an API is governed by its terms, not by a code licence. AIR sends audio or data to every external provider that is enabled and has credentials, and does not check its terms. Read them (commercial use, training, unreleased music) before you enable a provider; see [PROVIDERS.md](PROVIDERS.md).

The following already restrict use:

- **Last.fm**: non-commercial unless you have an agreement.
- **MusicBrainz**: core data is CC0, supplementary data has other terms. Rate limits and User-Agent rules apply.
- **Lyrics**: lyrics returned by any catalog are not cleared for publication.

## AIR's own data

- The prompts and tag vocabularies in `prompts/` and the schemas in `schemas/` belong to Music Angels.
- Test audio of the automated tests is generated with ffmpeg (sine tones). `tests/music/` holds private tracks for local checks of the model services: they are never uploaded to a provider and never go into an image.

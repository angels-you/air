# allinone — структура трека (All-In-One)

HTTP-сервис поверх модели [All-In-One](https://arxiv.org/abs/2307.16425) (Taejun Kim, Juhan Nam): темп, доли, сильные доли, позиция каждой доли в такте и секции трека (intro, verse, chorus, bridge, inst, solo, break, outro). Один процесс, модель в памяти, один трек за раз. Ничего не обучается и не сохраняется: загруженный файл, стемы и спектрограммы живут только на время запроса.

## Какая библиотека и почему

Используется форк **[openmirlab/all-in-one-infer](https://github.com/openmirlab/all-in-one-infer)** (пакет `allin1_infer` 3.1.0), закреплённый на коммите `c83bc00800fe5e6edf568ace427fd35587d7d567` (main после тега v3.1.0), а не оригинальный `allin1` ([mir-aidj/all-in-one](https://github.com/mir-aidj/all-in-one), PyPI `allin1` 1.1.0):

| | `allin1` (оригинал) | `all-in-one-infer` (форк) |
|---|---|---|
| madmom | нужен madmom из git (Cython, не собирается на современных Python/numpy) | `madmom-infer` — чистый Python (numpy/scipy), закреплён коммитом |
| natten | компилируемое расширение, привязано к версии torch/CUDA | neighborhood attention на чистом PyTorch |
| demucs | оригинальный `demucs` + torchaudio | `demucs-infer` 4.4.0, без torchaudio |
| веса | те же `taejunkim/allinone` на Hugging Face | те же, с проверкой SHA-256 |
| готовые стемы | нет | да (`stems_input`) |

Веса и архитектура те же, что у оригинала; форк только убирает неустанавливаемые зависимости. Проверено на Python 3.11, macOS arm64, torch 2.6.0, numpy 2.4.6: `pip check` чистый, компилятор не нужен.

Внутри сервис делает: ffmpeg → 44.1 кГц стерео → HTDemucs (`htdemucs`, 4 стема) → спектрограммы стемов → ансамбль из 8 моделей `harmonix-all` → DBN-декодер долей и подбор границ секций.

## Запуск

```sh
cp .env.example .env
docker compose up --build -d
curl http://localhost:8090/readyz
```

Веса (8 чекпойнтов по 1.4 МБ и `htdemucs` 84 МБ) скачиваются **при сборке образа** и лежат в `/models`; во время работы сеть не нужна (проверено: модель грузится при недоступной сети). Модель загружается при старте процесса; `/readyz` отвечает 200 только когда и структурная модель, и сепаратор в памяти.

NVIDIA GPU (не проверялось): `docker compose -f compose.yaml -f compose.gpu.yaml up --build -d`.

Нативно (так сервис проверялся):

```sh
python3.11 -m venv venv && venv/bin/pip install torch==2.6.0 && venv/bin/pip install -r requirements.txt
ALLINONE_WORK=/tmp/allinone venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8090 --workers 1
```

## API

- `GET /healthz` — процесс жив (всегда 200), состояние модели, `busy`, пик RSS.
- `GET /readyz` — 200, когда модель загружена; иначе 503 с тем же телом (`status`: `loading` или `failed`, `error`).
- `POST /v1/analyze` — тело запроса: сырые байты аудио (не multipart). Любой формат, который читает ffmpeg; сервис сам приводит к 44.1 кГц стерео. `Authorization: Bearer <key>`, если задан `ALLINONE_API_KEY`.
- `POST /v1/analyze-stems` — `multipart/form-data` с четырьмя файлами `bass`, `drums`, `other`, `vocals`: стемы **htdemucs** того же трека. Сепарация пропускается — это ~80% времени `/v1/analyze`. Ответ тот же, `separator` = `uploaded_stems`. Стемы другой модели дадут другой (хуже) результат: структурная модель обучена на стемах htdemucs.

```sh
curl --fail-with-body --max-time 1800 -H 'Content-Type: application/octet-stream' \
  --data-binary @song.wav http://localhost:8090/v1/analyze
```

Реальный ответ (трек 338 с, массивы сокращены):

```json
{
  "model": "harmonix-all", "version": "3.1.0", "separator": "htdemucs", "device": "cpu",
  "duration": 338.36, "processing_ms": 264782,
  "bpm": 83,
  "beats": [0.74, 1.49, 2.21, 2.93, 3.64],
  "downbeats": [0.74, 3.64],
  "beat_positions": [1, 2, 3, 4, 1],
  "beat_strength": 0.523, "downbeat_strength": 0.5188,
  "segments": [
    {"start": 0.0, "end": 0.02, "label": "start", "confidence": 0.7172},
    {"start": 0.02, "end": 23.87, "label": "intro", "confidence": 0.97, "boundary": 0.2713},
    {"start": 47.01, "end": 64.35, "label": "verse", "confidence": 0.9607, "boundary": 0.285},
    {"start": 64.35, "end": 87.49, "label": "chorus", "confidence": 0.5308, "boundary": 0.1785}
  ]
}
```

Поля:

- `bpm` — самый частый интервал между долями в целых BPM (так считает модель); `null`, если долей меньше двух.
- `beats`, `downbeats` — секунды от начала загруженного файла. `beat_positions` — номер доли в такте, 1 — сильная. Декодер знает только такты по 3 и 4 доли.
- `beat_strength`, `downbeat_strength` — средняя активация модели в найденных долях (0..1). Низкое значение — ритм выражен слабо.
- `segments[].label` — `start`, `end`, `intro`, `outro`, `break`, `bridge`, `inst`, `solo`, `verse`, `chorus`. `start`/`end` — тишина до и после музыки; модель почти всегда оставляет на краях файла секцию в несколько кадров (адаптер AIR такие склеивает с соседом).
- `segments[].confidence` — средняя softmax-вероятность выбранной метки по секции; `boundary` — пик активации границы у начала секции. Это оценки модели, **не калиброванные вероятности**.
- Покадровые активации (100 кадров/с) наружу не отдаются, только эти агрегаты.

Ошибки: `{"error": {"code": "...", "message": "..."}}`.

| HTTP | code | Когда |
|---|---|---|
| 401 | `unauthorized` | нет или неверный ключ |
| 413 | `too_large`, `too_long` | больше `ALLINONE_MAX_BYTES` / `ALLINONE_MAX_SECONDS` |
| 415 | `unsupported_media` | multipart на `/v1/analyze` или не multipart на `/v1/analyze-stems` |
| 422 | `invalid_audio`, `too_short` | не декодируется, пусто, короче 5 с, стемы разной длины |
| 429 | `busy` | идёт анализ другого трека (`Retry-After: 30`) |
| 503 | `not_ready`, `model_unavailable` | модель грузится / не загрузилась |
| 500 | `inference_failed` | ошибка модели, подробности в логе |

## Замеры

Apple Silicon (arm64, 10 ядер), CPU, `ALLINONE_THREADS=4`, машина при этом была загружена другими задачами (load average ~30), так что времена — верхняя оценка:

| Трек | Длина | `/v1/analyze` | BPM | Секций |
|---|---|---|---|---|
| non-ai-russian-female-vocal | 338 с | 265 с | 83 | 15 |
| non-ai-male-vocal | 325 с | 271 с | 118 | 18 |
| non-ai-no-vocals | 246 с | 201 с | 125 | 13 |
| non-ai-female-vocal | 213 с | 199 с | 107 | 13 |
| ai-100percent | 195 с | 144 с | 150 | 16 |
| ai-100percent, `/v1/analyze-stems` | 195 с | **33 с** | 150 | 16 |

Примерно 0.75–0.9× реального времени. На треке 338 с: HTDemucs ≈ 208 с, спектрограммы 7 с, ансамбль и декодер 50 с.

### В контейнере (linux/arm64, Docker Desktop 6 CPU, `--memory 6g`, read-only, cap-drop ALL)

| Трек | Длина | Время | Пик памяти контейнера |
|---|---|---|---|
| ai-100percent | 195 с | 204 с | 2.0 ГиБ |
| non-ai-no-vocals | 246 с | 223 с | 2.85 ГиБ |
| non-ai-russian-female-vocal | 338 с | 355 с | 3.8 ГиБ |
| то же, `/v1/analyze-stems` (стемы настоящего сервиса demucs) | 338 с | 104 с | 3.2 ГиБ |
| ai-100percent, `--network none` | 195 с | 159 с | 2.35 ГиБ |

Ответы контейнера совпали с нативными полностью (доли, секции, confidence). **Память растёт с длиной трека линейно: примерно 0.6 ГБ + 11 МБ на секунду аудио** (на macOS RSS был вдвое меньше — там сжатая память). Поэтому в compose по умолчанию `ALLINONE_MAX_SECONDS=600` и `mem_limit: 8g`: более длинный трек получит 413 `too_long`, а не OOM. Для 30-минутных треков нужно ~20 ГБ — не проверялось. `/work` в compose — tmpfs, он входит в лимит памяти.

Стемы настоящего сервиса demucs (demucs 4.0.1, `shifts=0`, блоки по 60 с, общий gain) дают близкий, но не побитово тот же результат, что собственная сепарация (shifts=1): тот же BPM и число долей, доли в пределах 10 мс, 13 из 15 секций те же; одна граница сдвинулась (142/168 с → 140/180 с), слабый `bridge` (confidence 0.34) стал `inst`, outro разделилось на два. Со стемами, сделанными тем же кодом, что внутри сервиса, ответ совпадает полностью.

BPM совпал с независимой оценкой librosa (83.05, 117.9, 125, 108), границы intro/verse и инструментальных частей — с таймкодами текста от whisper.

## Go-клиент

```go
import allinone "github.com/angels-you/air/services/allinone/client"

c := allinone.New("http://air-allinone:8090")
c.APIKey = os.Getenv("ALLINONE_API_KEY")

if _, err := c.Ready(ctx); err != nil { /* модель не загружена */ }

r, err := c.AnalyzeFile(ctx, "audio_44100_stereo.wav")
// или готовые стемы htdemucs:
r, err = c.AnalyzeStems(ctx, allinone.Stems{Bass: "bass.wav", Drums: "drums.wav", Other: "other.wav", Vocals: "vocals.wav"})
```

Ошибки сервиса — `*allinone.Error` (`Status`, `Code`, `Message`, `RetryAfter`). Файлы передаются потоком. CLI:

```sh
go run ./services/allinone/cmd/allinone -url http://localhost:8090 song.wav
go run ./services/allinone/cmd/allinone -url http://localhost:8090 -stems ./stems-folder
go run ./services/allinone/cmd/allinone -url http://localhost:8090 -ready
```

## Настройки

| ENV | По умолчанию | Смысл |
|---|---|---|
| `ALLINONE_DEVICE` | `cpu` | `cpu`, `cuda`, `auto` (MPS библиотекой не поддерживается) |
| `ALLINONE_MODEL` | `harmonix-all` | ансамбль 8 моделей или `harmonix-fold0`..`7` (одна модель, быстрее, менее точно). В Docker это ещё и build-arg: в образ кладутся веса именно этой модели |
| `ALLINONE_THREADS` | `4` | потоки torch на CPU |
| `ALLINONE_MAX_BYTES` | `419430400` | предел загрузки (на каждый стем отдельно) |
| `ALLINONE_MAX_SECONDS` | `1800` (в compose `600`) | предел длительности; память ≈ 0.6 ГБ + 11 МБ/с |
| `ALLINONE_API_KEY` | пусто | bearer-токен |
| `ALLINONE_WORK` | `/work` | временная папка запросов |
| `ALLINONE_PRELOAD` | `true` | грузить модель при старте; `false` только для тестов |
| `ALLINONE_PORT` | `8090` | порт на хосте (compose) |

Куда ложатся веса: структурная модель — `$TORCH_HOME/hub/checkpoints`, htdemucs — `$HOME/.cache/demucs-infer` (demucs-infer не смотрит на `TORCH_HOME`/`XDG_CACHE_HOME`). В образе `HOME=/models`, `TORCH_HOME=/models/torch`.

## Лицензии

| Что | Лицензия |
|---|---|
| код `all-in-one-infer`, оригинальный `all-in-one` | MIT |
| `madmom-infer` (переписанные алгоритмы madmom; его модели не используются, здесь нужен только DBN-декодер без весов) | BSD-2-Clause |
| `demucs-infer`, Demucs | MIT |
| веса `htdemucs` (`955717e8-8726e21a.th`, dl.fbaipublicfiles.com) | в манифесте demucs-infer — MIT; у Meta отдельной лицензии на веса нет, репозиторий MIT |
| веса `harmonix-*` (`huggingface.co/taejunkim/allinone`) | **противоречие**: карточка модели на Hugging Face — `license: mit`; манифест форка (`config/checkpoints.toml`) и его README — `CC-BY-NC-SA-4.0` |

Веса обучены на Harmonix Set (коммерческая музыка, аннотации открыты, аудио — нет). Пока автор весов письменно не подтвердил MIT, считать их **некоммерческими**: в `COMMERCIAL_MODE=true` провайдер должен оставаться выключенным (`commercial_allowed: false` в `config/providers.json`).

## Проверка

```sh
# Python: настоящий ffmpeg, модель подменена
ALLINONE_PRELOAD=false ALLINONE_WORK=/tmp/allinone python -m pytest tests -q
# Go
go test ./services/allinone/... ./internal/providers/local/ -run 'AllInOne|Analyze|Ready|Errors'
```

Образ `angelsyou/air-allinone:dev` (linux/arm64, 1.91 ГБ) собран и проверен: healthcheck healthy, работа без сети, read-only с tmpfs, non-root, обе ручки через Go CLI. linux/amd64 и GPU не собирались.

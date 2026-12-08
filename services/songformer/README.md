# songformer — структура трека (SongFormer)

HTTP-сервис поверх модели [SongFormer](https://github.com/ASLP-lab/SongFormer) (ASLP-lab): секции трека — intro, verse, pre, chorus, bridge, instrumental, outro, silence — с началом и концом в секундах. Один процесс, модели в памяти, один трек за раз. Ничего не обучается и не сохраняется: загруженный файл живёт только на время запроса.

Сервис отвечает общим интерфейсом структуры AIR ([services/structure](../structure/structure.go)): тот же ответ даст любая другая модель структуры, и AIR подключает её без нового кода.

Делает то же, что секции у [allinone](../allinone/README.md), но быстрее и без разделения на стемы: SongFormer читает весь микс. Доли и сильные доли (beats, downbeats) он **не** определяет — они остаются за allinone или librosa.

## Лицензии: прочитать до включения

| Что | Лицензия |
|---|---|
| Код SongFormer (в образе: модель, постобработка, таблица меток, конфигурация) | CC BY 4.0 |
| Веса SongFormer (`ASLP-lab/SongFormer`) | CC BY 4.0, нужна атрибуция |
| MusicFM, второй энкодер: код и веса `minzwon/MusicFM` | MIT |
| **MuQ, первый энкодер: веса `OpenMuQ/MuQ-large-msd-iter`** | **CC BY-NC 4.0 — некоммерческая** |
| `facebook/wav2vec2-conformer-rope-large-960h-ft` — только `config.json`, без весов | Apache-2.0 |

SongFormer не работает без MuQ, а его веса некоммерческие: секции — производное от этих весов. Для коммерческого использования нужна лицензия Tencent на MuQ (то же ограничение, что у сервиса [muq](../muq/README.md)). Поэтому веса **не запечены в образ**, а скачиваются в том; AIR лицензии не проверяет — модель работает, когда включена.

## Веса

Четыре репозитория Hugging Face, закреплены ревизией, файлы проверяются по SHA-256 (`app/weights.py`), всего 2.8 ГБ:

| Папка в томе | Репозиторий @ ревизия | Файлы |
|---|---|---|
| `songformer/` | `ASLP-lab/SongFormer` @ `a75880ed…` | `SongFormer.safetensors` (100 МБ) |
| `muq-large-msd-iter/` | `OpenMuQ/MuQ-large-msd-iter` @ `0562a578…` | `config.json`, `model.safetensors` (1.3 ГБ) |
| `musicfm/` | `minzwon/MusicFM` @ `4513b38b…` | `pretrained_msd.pt` (1.3 ГБ), `msd_stats.json` |
| `wav2vec2-conformer/` | `facebook/wav2vec2-conformer-rope-large-960h-ft` @ `6b36ef01…` | `config.json` |

```sh
docker compose --profile init run --rm weights     # один раз: скачать в том и проверить sha256
docker compose run --rm songformer python -m app.download --check   # только проверка, без сети
```

Сервер сам ничего не скачивает (`HF_HUB_OFFLINE=1`); без весов `/readyz` отвечает 503 `failed` со списком недостающих файлов. Чекпойнт MusicFM — pickle; он читается с `weights_only=True`, то есть как тензоры, без выполнения кода. Запечь веса в образ можно сборкой с `--build-arg BAKE_WEIGHTS=1` — такой образ несёт лицензию MuQ, не публикуйте его как коммерческий.

Код SongFormer и MusicFM берётся при сборке образа с GitHub по коммиту (`139b2aa3…` и `b83ebedb…`), только файлы, нужные для инференса. Пакет `msaf`, который файл модели импортирует ради оценки качества, заменён заглушкой.

## Запуск

```sh
cp .env.example .env
docker compose --profile init run --rm weights
docker compose up -d --build
curl http://127.0.0.1:20011/readyz
```

Контейнер слушает 8080 (другим контейнерам: `http://air-songformer:8080`), compose публикует его только на `127.0.0.1:20011`. Файловая система только для чтения, пользователь не root, capabilities сняты, загрузка лежит в tmpfs `/tmp`.

NVIDIA GPU (linux/amd64): `docker compose -f compose.yaml -f compose.gpu.yaml up -d --build`. **На GPU сервис не запускался.**

Через скрипты AIR: `cmd/services.sh build songformer && cmd/services.sh weights && PUBLISH=1 cmd/services.sh up songformer`.

## API

- `GET /healthz` — процесс жив.
- `GET /readyz` — 200, когда все три модели в памяти (`device`, `threads`, `window_seconds`, `labels`, `load_seconds`, `busy`); иначе 503 с тем же телом, `status`: `loading` или `failed` и `error`.
- `POST /v1/structure` — тело запроса: сырые байты аудио (не multipart). Любой формат, который читает ffmpeg; сервис сам приводит к 24 кГц моно. `Authorization: Bearer <key>`, если задан `SONGFORMER_API_KEY`.

```sh
curl --fail-with-body --max-time 900 -H 'Content-Type: application/octet-stream' \
  --data-binary @song.wav http://127.0.0.1:20011/v1/structure
```

Реальный ответ контейнера (трек 195 с, CPU; из 16 сегментов показаны четыре):

```json
{
  "provider": "songformer",
  "duration": 194.832,
  "segments": [
    {"start": 0, "end": 14.521, "label": "intro", "confidence": 0.3884},
    {"start": 14.521, "end": 27.241, "label": "chorus", "confidence": 0.6768},
    {"start": 27.241, "end": 40.082, "label": "chorus", "confidence": 0.5732},
    {"start": 40.082, "end": 52.802, "label": "bridge", "confidence": 0.2658}
  ],
  "model": "SongFormer",
  "version": "code 139b2aa3b14b, weights a75880ed1b73",
  "device": "cpu",
  "window_seconds": 60,
  "confidence_type": "mean_softmax_probability",
  "processing_ms": 207653
}
```

`provider`, `duration`, `segments` (`start`, `end`, `label`) — общий интерфейс; остальное сервис добавляет от себя. Метки — типы секций AIR ([models/section](../../models/section/list.go)): модель называет их `inst` и `pre-chorus`, сервис отвечает `instrumental` и `pre`; остальные шесть совпадают. Сегменты идут по порядку, не пересекаются и покрывают трек от 0 до `duration`. `confidence` — средняя softmax-вероятность метки по кадрам сегмента: оценка модели, не калиброванная вероятность, сравнивать её с оценками других моделей нельзя.

Ошибки — `{"error": {"code", "message"}}`:

| Статус | `code` | Когда |
|---|---|---|
| 400 | `bad_request`, `cancelled` | пустое тело, неверный `Content-Length`, клиент отключился |
| 401 | `unauthorized` | неверный ключ |
| 413 | `too_large`, `too_long` | больше `SONGFORMER_MAX_MB` или `SONGFORMER_MAX_SECONDS` |
| 415 | `bad_request` | multipart вместо сырых байтов |
| 422 | `invalid_audio`, `too_short` | ffmpeg не прочитал файл; короче 10 с |
| 429 | `busy` | трек уже обрабатывается (`Retry-After: 10`) |
| 500 | `internal` | ошибка инференса (подробности только в логе) |
| 503 | `not_ready`, `model_unavailable` | модели загружаются; не загрузились |

## Как обрабатывается трек

Инференс повторяет `src/SongFormer/infer/infer.py` автора, который работает только на CUDA и только пакетно:

1. ffmpeg → 24 кГц моно float32.
2. Трек режется на окна по `SONGFORMER_WINDOW_SECONDS`.
3. Каждое окно проходит через оба энкодера (MuQ и MusicFM) целиком и ещё раз кусками по 30 с; берётся 10-й скрытый слой, четыре эмбеддинга склеиваются.
4. SongFormer (веса EMA) отвечает логитами меток и границ, 8.333 кадра в секунду; набор меток — `SongForm-HX-8Class`.
5. Постобработка автора (пики границ, метка сегмента, слияние коротких краёв) → сегменты.

Отличия от кода автора: окно настраивается (у автора всегда 420 с), CPU поддержан, хвост окна до 1024 сэмплов отбрасывается (у автора на нём бесконечный цикл), последний сегмент дотянут до длины трека.

**Окно.** У автора 420 с — на GPU так и остаётся. На CPU время и память растут быстрее длины окна, поэтому по умолчанию 60 с. Трек целиком (213 с одним окном) на машине с 16 ГБ в память не поместился. Что меняется с окном, на двух треках:

- 60 и 120 с дали одни и те же секции с границами в пределах 0.25 с (при 120 с последние 2.5 с названы outro).
- 30 с — быстрый режим: окно равно куску, энкодеры проходят его один раз вместо двух. Границы те же, что при 60 с, но **метки грубее**: модели не хватает контекста, и часть verse, intro и bridge она называет chorus (на треке 195 с — 5 из 16 секций, на треке 213 с — 1 из 10). Годится, когда нужны границы и скорость важнее названий.

## Замеры (2026-12-08)

Нативно, macOS arm64, 4 потока, torch 2.6.0 (машина была занята другими задачами):

| Трек | Окно | Время | На секунду аудио | Пик RSS |
|---|---|---|---|---|
| 195 с | 30 с | 40 с | 0.21 с | 4.3 ГБ |
| 195 с | 60 с | 70 с | 0.36 с | 5.6 ГБ |
| 213 с | 30 с | 46 с | 0.22 с | 4.5 ГБ |
| 213 с | 60 с | 75–87 с | 0.35–0.41 с | 5.5–5.9 ГБ |
| 213 с | 120 с | 121 с | 0.57 с | 4.9 ГБ |

Загрузка моделей — 12 с. Время окна 60 с по этапам (трек 213 с): MuQ целиком 24.7 с, MusicFM целиком 24.2 с, MuQ кусками 18.5 с, MusicFM кусками 17.8 с, сам SongFormer 0.5 с — всё время уходит на два энкодера.

В контейнере (linux/arm64, Docker Desktop, 4 потока, `--memory 7g`, read-only, cap-drop ALL; рядом работали ещё полтора десятка контейнеров):

| Трек | Окно | Время | Пик памяти |
|---|---|---|---|
| 195 с | 60 с | 208 с | 4.4 ГиБ |
| 338 с | 60 с | 351 с | 4.7 ГиБ |
| 195 с | 30 с | 91 с | 4.1 ГиБ |

Загрузка моделей в контейнере — 26–40 с, после неё процесс занимает 3.3 ГиБ. Задание `weights` скачало 2.8 ГБ в пустой том и проверило sha256. Секции контейнера совпали с нативными. Память от длины трека почти не зависит (окна обрабатываются по одному), поэтому лимит 8 ГБ в compose с запасом.

**Сравнение с allinone на CPU.** Те же треки, тот же Docker Desktop, замеры allinone из [его README](../allinone/README.md) (другой день, сравнение приблизительное):

| | Трек 195 с | Трек 338 с |
|---|---|---|
| allinone, `/v1/analyze` (сам делит на стемы) | 204 с | 355 с |
| allinone, `/v1/analyze-stems` (стемы уже есть от demucs) | — | 104 с |
| songformer, окно 60 с | 208 с | 351 с |
| songformer, окно 30 с | 91 с | не измерялось |

То есть **на CPU в Docker SongFormer с окном 60 с не быстрее allinone**; быстрее он нативно (70 с против 144 с на треке 195 с) и с окном 30 с. Его выигрыш на CPU в другом: он не ждёт demucs, не растёт по памяти с длиной трека и не ограничен 600 секундами. Обещанная автором скорость — про GPU: 2–4 с на трек на NVIDIA L40 против 9–12 с у All-In-One.

Не проверено: GPU, linux/amd64, треки длиннее шести минут, качество разметки на размеченных данных — секции сравнивались только на глаз, и с allinone они расходятся (на треке 338 с allinone начал с двух intro и verse, SongFormer — с intro и chorus).

## Конфигурация

| Ключ | По умолчанию | Смысл |
|---|---|---|
| `SONGFORMER_DEVICE` | `cpu` | `cpu`, `cuda`, `auto` |
| `SONGFORMER_THREADS` | 4 | потоки torch на CPU |
| `SONGFORMER_WINDOW_SECONDS` | 60 на CPU, 420 на GPU | сколько секунд энкодеры читают за раз; кратно 30, от 30 до 420. 30 — вдвое быстрее, метки грубее |
| `SONGFORMER_MAX_MB` / `SONGFORMER_MAX_SECONDS` | 512 / 1800 | пределы входа |
| `SONGFORMER_DECODE_TIMEOUT` | 120 | секунд на ffmpeg |
| `SONGFORMER_API_KEY` | пусто | bearer-токен сервиса |
| `SONGFORMER_MODELS_DIR` | `/models/songformer` | папка весов |

В AIR: `SONGFORMER_ENABLED=true`, `SONGFORMER_URL` (по умолчанию `http://air-songformer:8080`), `SONGFORMER_API_KEY`, `SONGFORMER_TIMEOUT` (900 с), `SONGFORMER_DEVICE` (`cuda` ставит провайдера в очередь `GPU_CONCURRENCY`). В отчёте `structure` берётся от `songformer`, если он ответил, иначе от `allinone`; провайдеры, вырезающие фрагмент припева (OpenAI Audio, Gemini, Qwen, ReccoBeats), ждут только его.

## Go

```go
import songformer "github.com/angels-you/air/services/songformer/client"

c := songformer.New("http://127.0.0.1:20011")
res, err := c.Structure(ctx, "song.wav") // *structure.Result: Provider, Duration, Segments
```

```sh
go run ./services/songformer/cmd/songformer -op ready
go run ./services/songformer/cmd/songformer -file song.mp3
```

## Тесты

```sh
python -m pytest tests -q        # API с подставной моделью (настоящий ffmpeg), части инференса без весов
go test ./services/structure/ ./services/allinone/client/ ./internal/providers/local/ -run 'Structure|SongFormer|Recognize|Clean'
```

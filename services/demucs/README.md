# air-demucs

Сервис разделения трека на stems (Demucs 4.0.1, PyTorch 2.5.1) для AIR и Go-клиент к нему.

На вход — один аудиофайл, на выход — ZIP: `vocals`, `drums`, `bass`, `other`, `instrumental` (drums + bass + other) и `manifest.json` с настройками и измеренными характеристиками stems (доля энергии каждого stem, уровни, присутствие вокала, вокальные сегменты). Модель загружается один раз при старте. Аудио никуда не передаётся и нигде не сохраняется: папка запроса удаляется после отправки ответа или при ошибке, остатки после аварии — при следующем старте.

## Запуск

```sh
cp .env.example .env
docker compose up -d --build
curl --fail http://127.0.0.1:8080/readyz
```

Образ CPU — 1.24 ГБ (linux/arm64, собран и проверен; linux/amd64 не собирался). Веса модели (`DEMUCS_MODEL`, по умолчанию `htdemucs`, 84 МБ) скачиваются **при сборке образа** в `/models` (`TORCH_HOME`); при работе сеть не нужна. Другая модель — пересборка с `--build-arg DEMUCS_MODEL=...` (compose передаёт его сам из `.env`).

GPU (NVIDIA, только linux/amd64):

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
```

Без Docker (так сервис проверялся, macOS arm64, Python 3.11, ffmpeg в PATH):

```sh
python3.11 -m venv venv && venv/bin/pip install -r requirements.txt
TORCH_HOME=/path/to/models DEMUCS_WORK_DIR=/path/to/work \
  venv/bin/python -m uvicorn service.app:app --host 127.0.0.1 --port 8080 --workers 1
```

## HTTP API

| Метод | Путь | Описание |
|---|---|---|
| GET | `/healthz` | процесс жив |
| GET | `/readyz` | модель загружена: `model`, `device`, `version`, `sources`, `sample_rate` |
| GET | `/v1/models` | то же, значения по умолчанию и лимиты |
| POST | `/v1/separate` | тело — аудиофайл, ответ — ZIP |

Тело POST — сам файл (не multipart), `Content-Type: application/octet-stream`. Декодирование — FFmpeg в 44.1 кГц стерео (WAV, FLAC, MP3, OGG/Opus, M4A/AAC, AIFF, WMA...); плейлисты и сетевые протоколы запрещены. AIR отправляет уже подготовленный `audio_44100_stereo.wav`.

| Параметр | По умолчанию | Значения |
|---|---|---|
| `format` | `wav` | `wav`, `flac` |
| `bits` | `16` | `16`, `24` |
| `shifts` | `DEMUCS_SHIFTS` (0) | 0–5: случайные сдвиги с усреднением; N сдвигов — в N раз дольше; при 0 результат детерминирован |
| `overlap` | `DEMUCS_OVERLAP` (0.25) | 0–0.75: перекрытие сегментов модели |
| `segment` | сегмент модели (7.8 с у htdemucs) | 2–7 с: меньше — меньше памяти |

```sh
curl --fail-with-body -X POST -H 'Content-Type: application/octet-stream' \
  --data-binary @song.wav 'http://127.0.0.1:8080/v1/separate' -o stems.zip
unzip -p stems.zip manifest.json
```

Если задан `DEMUCS_API_KEY`, запросы `/v1/*` требуют `Authorization: Bearer <key>`.

### manifest.json

Реальный ответ (трек без вокала, 245.8 с; сегменты и stems сокращены):

```json
{
  "model": "htdemucs", "version": "demucs 4.0.1", "torch": "2.5.1", "device": "cpu",
  "format": "wav", "bits": 16, "sample_rate": 44100, "channels": 2,
  "duration_seconds": 245.832, "gain": 1.0,
  "shifts": 0, "overlap": 0.25, "segment": null, "block_seconds": 60.0,
  "processing_seconds": 182.842,
  "features": {
    "vocals_energy_ratio": 0.0059, "drums_energy_ratio": 0.4873,
    "bass_energy_ratio": 0.2113, "other_energy_ratio": 0.2956,
    "vocals_rms_dbfs": -36.95, "vocals_peak_dbfs": -4.06,
    "instrumental_rms_dbfs": -14.2, "instrumental_peak_dbfs": -1.52,
    "drums_active_ratio": 0.998, "bass_active_ratio": 0.7967, "other_active_ratio": 0.8211,
    "vocals_to_instrumental_db": -22.75,
    "vocal_presence": 0.0264, "vocal_presence_audible": 0.0265,
    "vocals_active_seconds": 6.5, "vocals_first_seconds": 15.8, "vocals_last_seconds": 184.1,
    "vocal_segments_count": 5, "vocals_detected": false,
    "vocals_active_rms_dbfs": -25.02, "vocals_active_to_instrumental_db": -9.36
  },
  "data": {
    "vocal_segments": [{"start": 15.8, "end": 16.9}],
    "vocal_segments_truncated": false,
    "thresholds": {"window_seconds": 0.1, "vocal_floor_dbfs": -40.0, "vocal_below_mix_db": 15.0}
  },
  "stems": [{"name": "vocals", "file": "vocals.wav", "bytes": 43364812}]
}
```

Характеристики считаются по разделённым сигналам до выходного `gain`:

| Ключ | Смысл |
|---|---|
| `<stem>_energy_ratio` | доля энергии stem в сумме энергий четырёх stems (в сумме 1); `null` для тишины |
| `<stem>_rms_dbfs`, `<stem>_peak_dbfs` | уровень stem (и `instrumental`), дБFS; `null` для тишины |
| `drums/bass/other_active_ratio` | доля окон 0.1 с, где RMS stem выше −50 дБFS |
| `vocals_to_instrumental_db` | энергия вокала относительно инструментала за весь трек, дБ |
| `vocal_presence` | доля длительности трека, занятая вокальными сегментами (0..1) |
| `vocal_presence_audible` | то же относительно звучащей части трека (без тишины) |
| `vocals_active_seconds`, `vocals_first_seconds`, `vocals_last_seconds`, `vocal_segments_count` | сколько секунд звучит вокал, где он вступает и заканчивается |
| `vocals_active_rms_dbfs`, `vocals_active_to_instrumental_db` | уровень вокала там, где он звучит, и относительно инструментала в тех же окнах |
| `vocals_detected` | `vocal_presence` ≥ 0.05 |
| `data.vocal_segments` | вокальные сегменты `[{start, end}]` в секундах, не больше 100 |

Вокальным считается окно 0.1 с, в котором RMS вокального stem выше −40 дБFS **и** не более чем на 15 дБ ниже RMS микса в этом же окне. Второе условие отбрасывает «протечки» инструментов в вокальный stem, которые сепаратор оставляет и на инструментальных треках. Флаги сглаживаются медианой 0.5 с, паузы короче 1 с внутри сегмента закрываются, сегменты короче 1 с отбрасываются. Пороги возвращаются в `data.thresholds`. Это эвристика поверх разделения, а не откалиброванная вероятность наличия вокала: бэк-вокал, вокодер или вокальные сэмплы тоже попадают в вокальный stem.

`gain` — один коэффициент для всех файлов (меньше 1, только если какой-то stem вышел бы за полную шкалу), поэтому относительные уровни stems сохраняются.

### Ошибки

JSON `{"code": "...", "message": "..."}`:

| HTTP | code | Причина |
|---|---|---|
| 400 | `invalid_audio`, `invalid_request` | пустое тело, неверный Content-Length |
| 401 | `unauthorized` | нет или неверный токен |
| 413 | `too_large`, `too_long` | больше `DEMUCS_MAX_UPLOAD_MB` / `DEMUCS_MAX_SECONDS` |
| 415 | `invalid_request` | не `application/octet-stream` |
| 422 | `invalid_audio`, `too_short`, `invalid_request` | не декодируется, короче 1 с, неверный параметр |
| 429 | `busy` | воркер занят дольше `DEMUCS_QUEUE_SECONDS` (`Retry-After: 10`) |
| 500 | `internal` | ошибка разделения |

Сервис выполняет одно разделение за раз; остальные запросы ждут очереди до `DEMUCS_QUEUE_SECONDS`. Если клиент закрыл соединение, разделение останавливается перед следующим блоком.

## Память и диск

`apply_model` из Demucs держит в памяти весь трек и все stems целиком, поэтому сервис сам режет трек на блоки по `DEMUCS_BLOCK_SECONDS` (60 с) с кроссфейдом 2 с; декодированный микс и stems лежат в файлах папки запроса. Память не растёт с длиной трека: это вес модели, один блок и один сегмент модели.

Замеры в контейнере (`angelsyou/air-demucs:dev`, linux/arm64, Docker Desktop 6 CPU / 11.6 ГБ, `--memory 4g`, `DEMUCS_THREADS=4`, htdemucs, shifts=0; хост был загружен другими задачами):

| Трек | Длительность | Время | Пик памяти контейнера (`docker stats`) |
|---|---|---|---|
| мужской вокал | 325.5 с | 251 с | 1.42 ГиБ |
| женский вокал (рус.) | 338.4 с (5.6 мин) | 256 с | 1.40 ГиБ |
| без вокала | 245.8 с | 183 с | 1.39 ГиБ |

Без нагрузки контейнер занимает ~0.35 ГиБ. От длины трека пик не зависит. Нативно на macOS arm64 (5 треков 195–338 с): 130–240 с на трек, пик RSS 1.2–1.6 ГБ; характеристики в контейнере и нативно совпали до последнего знака. Лимит памяти в `compose.yaml` — 4 ГБ (`DEMUCS_MEMORY`). GPU не измерялся.

Диск в `/work` на время запроса: декодированный микс и четыре stems в float32, затем пять файлов и ZIP — в пике около 2.3 МБ на секунду аудио при WAV 16 бит (≈0.8 ГБ на 5.5 минут, ≈4.2 ГБ на 30 минут).

## Конфигурация

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `DEMUCS_MODEL` | `htdemucs` | модель: `htdemucs`, `htdemucs_ft` (ансамбль, ~4× дольше), `hdemucs_mmi`, `mdx`, `mdx_extra` |
| `DEMUCS_DEVICE` | `cpu` | `cpu`, `cuda`, `auto` |
| `DEMUCS_THREADS` | `4` | потоки PyTorch |
| `DEMUCS_SHIFTS` | `0` | сдвиги по умолчанию |
| `DEMUCS_OVERLAP` | `0.25` | перекрытие сегментов по умолчанию |
| `DEMUCS_BLOCK_SECONDS` | `60` | длина блока (не меньше 20) |
| `DEMUCS_MAX_UPLOAD_MB` | `512` | предел загрузки |
| `DEMUCS_MAX_SECONDS` | `1800` | предел длительности (как `AUDIO_MAX_DURATION` AIR) |
| `DEMUCS_DECODE_TIMEOUT` | `120` | тайм-аут FFmpeg, с |
| `DEMUCS_QUEUE_SECONDS` | `300` | ожидание занятого воркера, 0 — сразу 429 |
| `DEMUCS_API_KEY` | пусто | bearer-токен `/v1/*` |
| `DEMUCS_WORK_DIR` | `/work` | папка запросов (очищается при старте) |
| `TORCH_HOME` | `/models` | кэш весов |

Один процесс uvicorn на контейнер; для параллельной обработки — несколько контейнеров.

## Go-клиент

Пакет `github.com/angels-you/air/services/demucs/client` (`demucs`), только стандартная библиотека.

```go
c := demucs.New("http://air-demucs:8080")
c.Token = os.Getenv("DEMUCS_API_KEY")

info, err := c.Ready(ctx) // модель загружена

res, err := c.Separate(ctx, "audio_44100_stereo.wav", "/tmp/reporter/job-1/stems", demucs.Options{
    Format: "wav", Bits: 16,
})
// res.Files["vocals"] == "/tmp/reporter/job-1/stems/vocals.wav"
// res.Features["vocal_presence"], res.Data["vocal_segments"]
```

`Separate` скачивает ZIP во временный файл в папке назначения, распаковывает и удаляет его. Распаковка безопасна: пишутся только stems, перечисленные в манифесте, с именем `^[a-z][a-z0-9_]{0,31}$` и файлом ровно `<name>.<format>` (имя файла собирается клиентом, а не берётся из архива), размер каждой записи сверяется с манифестом и с `Options.MaxStemBytes` (по умолчанию 512 МиБ), весь архив ограничен при скачивании. При ошибке уже записанные файлы удаляются. Редиректы не выполняются. Ошибка сервиса — `*demucs.APIError` (`Status`, `Code`, `Message`, `RetryAfter`).

```sh
go run ./services/demucs/cmd/demucs -url http://127.0.0.1:8080 -ready
go run ./services/demucs/cmd/demucs -url http://127.0.0.1:8080 -in song.wav -out stems/
```

## Адаптер AIR

`internal/providers/local/demucs.go`: отправляет `audio_44100_stereo.wav`, распаковывает stems (WAV 16 бит) в `<job>/stems/` и возвращает их как артефакты `vocals`, `drums`, `bass`, `other`, `instrumental` (Whisper берёт `vocals`). Папку задачи удаляет AIR после задачи. Настройки AIR: `DEMUCS_ENABLED`, `DEMUCS_URL`, `DEMUCS_API_KEY`, `DEMUCS_MODEL` (если задана и не совпадает с моделью контейнера — провайдер `unavailable`), `DEMUCS_DEVICE`, `DEMUCS_TIMEOUT`.

## Тесты

```sh
go test ./services/demucs/... ./internal/providers/local/ -run 'Demucs|Separate|Unpack|Errors'
cd services/demucs && python -m pytest tests -q   # поддельная модель, веса не нужны; нужен ffmpeg, httpx, pytest
```

## Лицензии

- Код Demucs — MIT (https://github.com/facebookresearch/demucs, репозиторий архивирован; форк автора: https://github.com/adefossez/demucs).
- Веса `htdemucs` распространяются тем же репозиторием (dl.fbaipublicfiles.com); отдельной лицензии на веса в репозитории нет. Модель обучена на MUSDB18-HQ и внутреннем наборе Meta из 800 треков; MUSDB18 распространяется для некоммерческих исследований. Допустимость коммерческого использования весов должен подтвердить администратор — до этого `DEMUCS_ENABLED` в коммерческом сервисе не включать (AIR этого не проверяет).
- PyTorch — BSD-3, FFmpeg из Debian — GPL/LGPL (вызывается как отдельный процесс).

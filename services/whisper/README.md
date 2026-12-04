# Whisper service

Текст песни (lyrics) одного трека: [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
(веса OpenAI Whisper в формате CTranslate2) за HTTP. Один контейнер — одна
модель в памяти. AIR вызывает сервис через адаптер
`internal/providers/local/whisper.go` и Go-клиент `services/whisper/client`.

Сервис ничего не дописывает: сегменты, похожие на галлюцинации, выбрасываются
и перечисляются в `dropped`; на инструментальном треке ответ —
`available=false`, пустой текст, `language=null`.

## Что возвращает

`POST /v1/transcribe` — тело запроса: байты аудио (не multipart). AIR шлёт WAV
16 кГц моно: vocals stem от demucs, если он есть, иначе исходный микс.

| Поле | Смысл |
|---|---|
| `available` | распознаны ли слова |
| `language`, `language_probability` | язык и вероятность детекции (null, если язык задан или слов нет) |
| `languages` | 5 лучших кандидатов детекции языка (усреднённые вероятности) |
| `text` | текст, по строке на сегмент |
| `segments[]` | `start`, `end` (секунды), `text`, `avg_logprob`, `no_speech_prob`, `compression_ratio`, `temperature`, `confidence`, `words[]` |
| `segments[].words[]` | `word`, `start`, `end`, `probability` |
| `confidence` | 0..1, см. ниже; не калиброванная вероятность |
| `avg_logprob`, `no_speech_prob`, `compression_ratio` | средние по оставленным сегментам, взвешенные по длительности |
| `word_probability`, `low_confidence_words` | средняя вероятность слова и доля слов с вероятностью < 0.5 |
| `word_count`, `vocal_seconds` | число слов и секунды, покрытые строками |
| `dropped[]` | выброшенные сегменты: `start`, `end`, `text`, `reason` и их меры |
| `duration`, `speech_seconds`, `signal_seconds` | длительность входа; секунды после VAD (null, если VAD выключен); секунды громче энергетического порога (null, если сигнал есть везде) |
| `model`, `version`, `device`, `compute_type`, `processing_ms` | чем и за сколько посчитано; `version` — версии faster-whisper, ctranslate2 и ревизия весов |

`avg_logprob`, `no_speech_prob`, `compression_ratio` Whisper считает на окно
30 с, поэтому у соседних сегментов они одинаковые.

`confidence` сегмента = √(exp(avg_logprob) · средняя вероятность слов),
умноженное на штраф за `compression_ratio` > 2.4 (до нуля при 3.4).
`confidence` трека — среднее по сегментам, взвешенное по длительности.

Query: `language` (ISO 639, по умолчанию детекция), `task=transcribe|translate`,
`word_timestamps` (true), `vad_filter` (по умолчанию `WHISPER_VAD_FILTER`),
`guard` (true; false — вернуть все сегменты как есть), `beam_size` (1–10).

Ошибки: `{"error": {"code", "message"}}`. 400 `bad_request`, 401
`unauthorized`, 413 `too_large` / `too_long`, 415, 422 `invalid_audio` /
`too_short` (< 1 с), 429 `busy` (`Retry-After: 5`, все слоты заняты), 503
`not_ready` (модель грузится) / `model_unavailable` (веса не загрузились), 500
`internal`.

`GET /healthz` — процесс жив. `GET /readyz` — 200 только когда модель в памяти.

## Настройка под пение

Проверено на шести треках `tests/music` (полные миксы, CPU, int8).

- **VAD выключен.** Silero VAD — детектор речи: на миксе с женским вокалом он
  оставил 71 с из 213, на русском треке — 1.5 с из 338 (и язык определился как
  en). Без VAD текст распознаётся целиком. Для vocals stem VAD может быть
  полезен (`WHISPER_VAD_FILTER=true`), но это не проверялось.
- **`condition_on_previous_text=false`** — плохое окно не заражает следующие
  (меньше зацикливаний).
- **Язык** определяет сам сервис: по 6 самым громким окнам по 30 с со всего
  трека, вероятности усредняются. Whisper смотрит только начало; на почти
  тихом начале vocals stem `large-v3-turbo` выдал «en 0.73» для русской песни
  и напечатал английский перевод вместо текста.
- **`no_speech_prob` в фильтрах не участвует.** На `small` он равен 0.3–0.97
  на чисто спетых строках и 0.57–0.8 на выдуманных; на `large-v3-turbo` он
  0.00 везде.
- **Энергетический порог** (`WHISPER_ENERGY_GATE_DB=-50` dBFS, RMS по 0.5 с):
  участки тише порога не декодируются (`clip_timestamps`). На миксе это ничего
  не меняет, на vocals stem убирает тишину между фразами — там Whisper
  выдумывает текст и декодирует очень медленно.
- **`max_new_tokens=192`** вместо 448: на шуме `small` зацикливается до лимита
  токенов на каждой температуре (15–25 с на попытку на CPU при 448). Сокращать
  набор температур (0 / 0.4 / 0.8) пробовали: быстрее, но зацикленные окна
  настоящих концовок остаются зацикленными и выбрасываются — оставлены
  шесть стандартных.
- `hallucination_silence_threshold` пробовали (2 с): выдуманную строку во
  вступлении он не убрал, время удвоил — не используется.

Фильтры галлюцинаций (`app/guard.py`, причина в `dropped[].reason`):

| reason | правило |
|---|---|
| `annotation` | описание звука вместо слов: `[Music]`, `(upbeat music)`, `ПОЗИТИВНАЯ МУЗЫКА`, одни ноты ♪ |
| `boilerplate` | титры субтитров: «Субтитры сделал …», «Редактор субтитров …», «Thanks for watching», amara.org |
| `low_logprob` | `avg_logprob` окна < −1.0 |
| `timing` | больше 35 букв в секунду (фраза, втиснутая в 0.1 с) |
| `compression` | `compression_ratio` окна или самой строки > 3.0 (петля) |
| `low_confidence` | средняя вероятность слов строки < 0.3 |
| `repeat` | одна и та же строка больше 8 раз подряд — лишние повторы |
| `sparse` | во всём треке осталось меньше 12 слов, покрывающих меньше 5 % длительности: текста нет вовсе (остатки в stem инструментала дают строки вроде «3.5 cm») |
| `isolated` | одинокая строка (нет соседей ближе 5 с с обеих сторон) до 6 слов со средней вероятностью слов < 0.6, либо типичная фраза-пустышка («Thank you.», «Let's go.») |

Пороги — ключи `WHISPER_GUARD_*` (см. `Limits` в `app/guard.py`). Фильтры
только выбрасывают сегменты; текст не меняется (кроме удаления символов ♪).
Цена: редкая настоящая одинокая неуверенная реплика тоже будет выброшена.

## Запуск

```sh
cp .env.example .env
docker compose up -d --build        # веса скачиваются при сборке образа
curl http://127.0.0.1:8080/readyz
```

Веса запекаются в образ (`--build-arg WHISPER_MODEL=small`), контейнер работает
офлайн (`HF_HUB_OFFLINE=1`, `WHISPER_OFFLINE=true`), файловая система только
для чтения, загрузки лежат в tmpfs `/tmp` и удаляются после ответа. Другая
модель — пересборка с другим `WHISPER_MODEL`; либо смонтировать каталог с
моделью CTranslate2 и указать его путь в `WHISPER_MODEL`.

В образе выставлены `ORT_DISABLE_TELEMETRY=1` и `HF_HUB_DISABLE_TELEMETRY=1`:
Linux-сборка onnxruntime (нужна faster-whisper для Silero VAD) содержит
клиент телеметрии; без переменной при импорте она пишет «Failed to persist
telemetry device ID». onnxruntime импортируется только при включённом VAD.

Без Docker:

```sh
python3.11 -m venv venv && venv/bin/pip install -r requirements.txt
HF_HOME=/path/to/models WHISPER_MODEL=small venv/bin/uvicorn app.main:app --port 8080
```

GPU (NVIDIA, linux/amd64, CUDA 12 + cuDNN 9):
`docker compose -f compose.yaml -f compose.gpu.yaml up -d --build`.
GPU-образ не собирался и не запускался.

Клиент:

```sh
go run ./services/whisper/cmd/whisper -url http://127.0.0.1:8080 -ready
go run ./services/whisper/cmd/whisper -url http://127.0.0.1:8080 -file track_16k_mono.wav
```

## Конфигурация

| Ключ | По умолчанию | Смысл |
|---|---|---|
| `WHISPER_MODEL` | `small` | имя модели faster-whisper или каталог с моделью |
| `WHISPER_DEVICE` | `cpu` | `cpu`, `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8`, `float16` (GPU), `int8_float16` … |
| `WHISPER_CPU_THREADS` | 4 | потоки одного запроса |
| `WHISPER_MAX_JOBS` | 1 | одновременные запросы; остальным 429 |
| `WHISPER_MAX_MB` / `WHISPER_MAX_SECONDS` | 200 / 1800 | пределы входа |
| `WHISPER_DECODE_TIMEOUT` | 120 | секунд на ffmpeg |
| `WHISPER_BEAM_SIZE` | 5 | beam search |
| `WHISPER_VAD_FILTER` | false | Silero VAD перед распознаванием |
| `WHISPER_ENERGY_GATE_DB` | −50 | порог сигнала, dBFS |
| `WHISPER_TEMPERATURES` / `WHISPER_MAX_NEW_TOKENS` | `0,0.2,0.4,0.6,0.8,1.0` / 192 | повторные попытки декодера и лимит токенов на окно |
| `WHISPER_LANGUAGE_SEGMENTS` | 6 | сколько окон по 30 с слушать для детекции языка |
| `WHISPER_GUARD_LOGPROB`, `_COMPRESSION`, `_WORD_PROB`, `_REPEAT`, `_LETTERS_PER_SECOND`, `_ISOLATED_GAP`, `_ISOLATED_WORDS`, `_ISOLATED_PROB`, `_SPARSE_WORDS`, `_SPARSE_SHARE` | −1.0, 3.0, 0.3, 8, 35, 5, 6, 0.6, 12, 0.05 | пороги фильтров |
| `WHISPER_OFFLINE` | false (в образе true) | не ходить в Hugging Face |
| `WHISPER_API_KEY` | пусто | Bearer-токен, если задан |

## Измерения

Нативно на Apple Silicon (arm64, 4 потока, int8), машина была занята другими
задачами, поэтому время — диапазон по нескольким прогонам. Шесть треков
`tests/music` по 195–338 с, полные миксы.

| Модель | Время на трек | Пик RAM процесса | Инструментал | Русский трек |
|---|---|---|---|---|
| `small` | 13–88 с | 1.3 ГБ | пусто, `available=false` | язык ru, слова с ошибками («Чистая хирия», «Блеги остывших звезд»), confidence 0.66 |
| `large-v3-turbo` | 29–99 с | 1.9 ГБ | 9 выдуманных фраз («Thank you.», «Let's go.») — все выброшены фильтрами, `available=false` | язык ru 0.999, текст почти без ошибок («Чистая химия», «Блики остывших звезд»), confidence 0.81 |
| `medium` (без сервиса, 2 трека) | 117 и 182 с | не измерялся | не проверялся | лучше `small`, хуже turbo |

`large-v3-turbo` заметно точнее `small` на пении (особенно не на английском)
при времени того же порядка, и быстрее и точнее `medium`. Но
`no_speech_prob` у него всегда 0, и на музыке без слов он выдумывает короткие
фразы: без фильтров `guard` его использовать нельзя.

Vocals stem от demucs (16 кГц моно, VAD выключен):

| Stem | `small` | `large-v3-turbo` |
|---|---|---|
| русский трек | 54 с, confidence 0.70 (микс 0.66), слов с ошибками меньше | 93 с, confidence 0.84 (микс 0.81) |
| мужской вокал (сигнал в 67 с из 325) | 9 с, 102 слова (микс: 78) | 38 с, 99 слов (микс: 100) |
| инструментал (остатки в stem) | 212 с, `available=false` | 78 с, `available=false` |

На stem инструментала `small` очень медленный: на шуме он зацикливается до
лимита токенов на каждой температуре. С VAD на русском stem (turbo) результат
близкий (208 слов против 213), время 64 с.

В Docker (linux/arm64, Docker Desktop, 4 CPU) `small` в несколько раз
медленнее, чем нативно на macOS: CTranslate2 в Linux-сборке для arm64 считает
int8 без Apple Accelerate. Текст отличается в деталях (другая арифметика —
другие пути beam search), язык и общий результат те же.

## Проверки

```sh
go test ./services/whisper/... ./internal/providers/local/ -run 'Whisper|Transcribe|Ready|Errors|Defaults'
venv/bin/python -m pytest services/whisper/tests     # из каталога services/whisper: pytest tests
```

`tests/test_guard.py` — фильтры на случаях из реальных прогонов;
`tests/test_service.py` — API и настоящий ffmpeg, модель подменена.

## Ограничения

- Whisper обучен на речи: на пении ошибается в словах, особенно `small` и не
  на английском. Таймкоды слов приблизительные на распевах.
- Вероятности не калиброваны. `available=false` не доказывает, что вокала
  нет, и наоборот.
- Обрыв соединения останавливает декодирование на сервере только когда
  декодер отдаёт очередной сегмент: на участке без слов он сегментов не
  отдаёт, и запрос дорабатывает до конца, занимая слот (остальным — 429).
- Распознанный текст — производные данные трека: не публиковать без прав.

## Лицензии

faster-whisper — MIT. CTranslate2 — MIT. Веса OpenAI Whisper — MIT
(`Systran/faster-whisper-*` — конвертации от SYSTRAN, MIT;
`large-v3-turbo` берётся из `mobiuslabsgmbh/faster-whisper-large-v3-turbo`,
MIT — сторонняя конвертация, проверьте перед коммерческим запуском). Silero
VAD (в составе faster-whisper) — MIT. FFmpeg в образе — пакет Debian
(GPL-сборка): учитывать при распространении образа.

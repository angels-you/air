# Essentia service

Локальный HTTP-сервис AIR поверх [Essentia](https://essentia.upf.edu/) и моделей MTG
(<https://essentia.upf.edu/models.html>). Модели загружаются один раз при старте в процесс анализа
(`app/worker.py`), который живёт всё время работы сервиса; на каждый трек новый интерпретатор не
запускается, в runtime ничего не скачивается. Анализ вынесен из HTTP-процесса, потому что Essentia держит
GIL секундами: в одном процессе `/ready` переставал отвечать на время анализа.

Что возвращает за один запрос:

| Часть | Алгоритм | Данные |
|---|---|---|
| Темп | `RhythmExtractor2013(multifeature)`, `BpmHistogramDescriptors`, `OnsetRate` | BPM, позиции долей, confidence (0..5.32 и 0..1), std темпа, два пика гистограммы BPM, onset rate |
| Тональность | `KeyExtractor` × 3 профиля (edma, bgate, temperley) | key, scale, strength, Camelot; ответ — чтение, с которым согласно большинство профилей (при равенстве — с большей strength), все три рядом |
| Гармония | `HPCP`, `ChordsDetection`, `ChordsDescriptors` | средний HPCP (12 бинов от A), топ аккордов, changes/number rate |
| Динамика | `DynamicComplexity`, `Danceability` (DFA) | dynamic complexity (dB), оценка громкости, danceability 0..~3 |
| Спектр | `Centroid`, `RollOff`, `Flatness`, `SpectralComplexity`, `ZeroCrossingRate`, `Dissonance`, `MFCC` | mean/std/min/max по не тихим кадрам |
| Модели на Discogs-EffNet | `TensorflowPredictEffnetDiscogs` + `TensorflowPredict2D` | 400 стилей Discogs (жанр + стиль), MTG-Jamendo genre / instrument / moodtheme / top50tags, mood happy / sad / relaxed / aggressive / party / acoustic / electronic, danceability, voice / instrumental, approachability, engagement, timbre (bright / dark) |
| Модели на MusiCNN | `TensorflowPredictMusiCNN` + `TensorflowPredict2D` | 50 тегов MSD, arousal / valence (DEAM, emoMusic, MuSe, шкала 1..9), 5 кластеров MIREX moods |
| Embeddings | те же extractors | по одному вектору на extractor: mean pooling по патчам, L2-нормализация (Discogs-EffNet 1280, MusiCNN 200, по желанию VGGish 128 и MAEST 768) |

Покадровые массивы наружу не отдаются: только статистика и позиции долей.

Модель пола исполнителя (`gender-*`) сознательно не входит в каталог, не загружается, даже если файл
положить в папку, а «гендерные» метки (`female vocalists`, `male vocalists`, …) вырезаются из списков
тегов: AIR не делает выводов о демографии по голосу.

У двухклассовых голов кроме среднего есть `shares` — доля патчей (примерно по секунде), где победил
класс: для `voice_instrumental` это доля трека с голосом (трек с редким вокалом в среднем «instrumental»,
но `shares.voice` показывает, сколько его).

`tonal_atonal-discogs-effnet-1` в каталог не входит и по умолчанию не загружается: с метками из своего json
она назвала «atonal» (0.96–0.99) все шесть проверочных треков, включая фортепианную балладу в ре мажоре.

Оценки моделей — средние активации sigmoid / softmax по патчам трека (`score_type: model_output`),
**не** откалиброванные вероятности. `strength` тональности и `confidence` ритма — нативные шкалы Essentia.

## 1. Платформы

| Платформа | Состояние |
|---|---|
| linux/amd64 | целевая: wheel `essentia-tensorflow==2.1b6.dev1389` (cp39–cp313, manylinux2014 x86_64). Образ собран и проверен под эмуляцией amd64 на Apple Silicon (см. §8) |
| linux/arm64 | **не поддерживается**: на PyPI нет aarch64-wheel ни `essentia`, ни `essentia-tensorflow`. На arm64-хосте образ работает только под эмуляцией amd64 (медленно) |
| macOS arm64 | wheel есть (`macosx_15_0_arm64`), сервис проверен нативно именно так |

Запасной путь для arm64 — ONNX-версии моделей (MTG публикует `.onnx` для большинства голов, но не для
`discogs-effnet-bs64-1` и `genre_discogs400`) поверх `onnxruntime` — не реализован: без wheel `essentia`
под aarch64 пришлось бы заново писать и mel-препроцессинг, и всю DSP-часть.

## 2. Запуск

```sh
cp .env.example .env
docker compose build
docker compose run --rm download        # веса в том models: core + musicnn, ~41 МБ
docker compose up -d
curl http://127.0.0.1:8091/ready
```

Веса живут в томе `/models` (`ESSENTIA_MODELS_DIR=/models/essentia`), сервис монтирует его read-only и
после установки весов работает без сети. `docker compose run --rm download core musicnn maest vggish`
ставит и необязательные наборы; `python download.py --list` показывает состав. Альтернатива —
запечь веса в образ: `docker build --build-arg BAKE_MODELS="core musicnn" .` (учтите лицензию весов).

| Набор | Файлы | Размер |
|---|---|---:|
| `core` (по умолчанию) | `discogs-effnet-bs64-1` + 19 голов | ~40 МБ |
| `musicnn` (по умолчанию) | `msd-musicnn-1` + deam, emomusic, muse, moods_mirex | ~3.5 МБ |
| `vggish` | `audioset-vggish-3` (только embedding 128) | 289 МБ |
| `maest` | `discogs-maest-30s-pw-519l-2` (embedding 768 + 519 стилей Discogs) | 348 МБ |

### Подключение других моделей

Каждая модель — пара `<name>.pb` + `<name>.json` из каталога MTG. Сервис при старте читает все json в
папке и по `inference.algorithm` решает, что это:

- extractor: `TensorflowPredictEffnetDiscogs`, `TensorflowPredictMusiCNN`, `TensorflowPredictVGGish`,
  `TensorflowPredictMAEST` — берётся выход с `output_purpose: embeddings`; если у графа есть свой выход
  `predictions` с классами и нет головы с тем же списком классов, он тоже считается (теги MSD у MusiCNN,
  519 стилей у MAEST);
- голова: `TensorflowPredict2D` с `inference.embedding_model.model_name`, равным имени загруженного
  extractor; входной и выходной узлы и классы — из json. Softmax на 2 класса → `classifiers`, Softmax на
  N классов → `categories`, Sigmoid → список тегов, Linear / Identity → `regressions`.

Поэтому новая модель из каталога MTG подключается без кода: положить два файла в том и перезапустить
сервис. `ESSENTIA_MODELS` ограничивает список extractors (`all`, `none` или имена через запятую).

## 3. HTTP API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | liveness: процесс отвечает |
| GET | `/ready` | readiness: essentia импортирована и модели в памяти; иначе 503 `not_ready`. Список загруженных extractors и голов |
| GET | `/v1/capabilities` | лимиты и загруженные модели |
| POST | `/v1/analyze` | анализ: тело запроса — байты аудио (`application/octet-stream`), не multipart и не URL |

Сервис сам ничего не скачивает. Вход декодируется ограниченным FFmpeg в mono float32 44.1 кГц без
нормализации громкости (для моделей — ресемплинг в 16 кГц внутри процесса), поэтому `technical` и
`descriptors.signal` описывают анализируемую копию, а не мастер: LUFS, True Peak и clipping берите у
провайдера ffmpeg.

```sh
curl --fail-with-body --max-time 600 -H 'Content-Type: application/octet-stream' \
  --data-binary @song.flac http://127.0.0.1:8091/v1/analyze > report.json
```

Ответ (`schema_version: 2`, сокращённо):

```json
{
  "schema_version": 2, "provider": "essentia", "version": "2.1-beta6-dev", "status": "complete",
  "technical": {"analysis_sample_rate_hz": 44100, "analysis_channels": 1, "duration_seconds": 213.3,
                "source_size_bytes": 18816078, "source_sha256": "..."},
  "music": {
    "rhythm": {"bpm": 120.0, "confidence": 3.9, "confidence_unit": 0.73, "beat_count": 420,
               "beats_seconds": [0.51, 1.01], "tempo_variation_bpm": 1.2, "onset_rate": 3.4,
               "bpm_histogram": {"first_peak_bpm": 120, "first_peak_weight": 0.9}},
    "tonal": {"key": "A", "scale": "minor", "strength": 0.81, "camelot": "8A", "profile": "edma",
              "profiles_agree": 3, "profiles": [], "hpcp_mean": {"bins": ["A", "A#"], "values": []}},
    "danceability": {"value": 1.2, "method": "essentia_dfa"},
    "chords": {"top": [{"chord": "Am", "share": 0.4}], "changes_rate": 0.08, "number_rate": 0.01}
  },
  "descriptors": {"signal": {}, "dynamics": {"dynamic_complexity_db": 3.1}, "spectral": {}},
  "models": {
    "score_type": "model_output",
    "extractors": [{"name": "discogs-effnet-bs64-1", "version": "3ed9af50d536", "patches": 210, "dimensions": 1280}],
    "genres": [{"label": "Electronic", "score": 0.41}],
    "subgenres": [{"label": "Synth-pop", "parent": "Electronic", "score": 0.41}],
    "moods": [], "instruments": [], "tags": [], "jamendo_genres": [], "vocals": [{"label": "voice", "score": 0.93}, {"label": "instrumental", "score": 0.07}],
    "classifiers": {"mood_happy": {"label": "happy", "score": 0.21, "classes": {"happy": 0.21, "non_happy": 0.79},
                                   "shares": {"happy": 0.12, "non_happy": 0.88}}},
    "regressions": {"deam": {"values": {"valence": 5.1, "arousal": 5.6}}},
    "categories": {"moods_mirex": {"classes": []}},
    "other": {"msd-musicnn-1_tags": []}
  },
  "embeddings": [{"type": "audio", "model": "discogs-effnet-bs64-1", "version": "3ed9af50d536", "dimensions": 1280,
                  "normalized": true, "aggregation": "mean_pooling", "segments": 210, "vector": []}],
  "warnings": [], "timings_ms": {"rhythm": 0, "models": 0}, "elapsed_ms": 0
}
```

Числа в примере иллюстративные. `status: partial` — отдельная стадия не отработала, причина в `warnings`.
Неизвестные значения — `null` или отсутствуют, никогда не `0`. Версия embedding — первые 12 hex sha256
файла весов: векторы сравнимы только при одинаковых `model` и `version`.

Ошибки: `{"error": {"code": "...", "message": "..."}}`.

| HTTP | code | Значение |
|---|---|---|
| 400 | `empty_audio`, `invalid_length` | пустое тело |
| 401 | `unauthorized` | неверный токен |
| 408 | `upload_timeout` | тело не пришло за `UPLOAD_TIMEOUT_SECONDS` |
| 413 | `upload_too_large`, `audio_too_long` | больше лимитов |
| 415 | `unsupported_encoding` | сжатое тело |
| 422 | `decode_failed`, `invalid_audio`, `too_short` | не аудио; короче 3 с |
| 429 | `busy` | все слоты заняты (`Retry-After: 5`) |
| 503 | `not_ready` | модели не загружены |
| 504 | `timeout` | не уложились в `ANALYSIS_TIMEOUT_SECONDS` |

По дедлайну процесс анализа убивается (504 `timeout`) и поднимается заново при следующем запросе
(повторная загрузка моделей ~15 с). `MAX_CONCURRENT` — число таких процессов; каждый держит свою копию
моделей (~0.5 ГБ в покое, до ~1 ГБ на треке нативно).

## 4. Go client и адаптер AIR

`client/` (MIT, только стандартная библиотека):

```go
c, err := client.New("http://air-essentia:8080", token)
ready, err := c.Ready(ctx)              // *client.APIError со статусом 503, пока модели не загружены
r, err := c.AnalyzeFile(ctx, wavPath)   // *client.Result
```

```sh
go run ./services/essentia/cmd/essentia -url http://127.0.0.1:8091                 # /ready
go run ./services/essentia/cmd/essentia -url http://127.0.0.1:8091 -file song.wav  # анализ
```

Адаптер `internal/providers/local/essentia.go` отправляет `audio_44100_mono.wav` и раскладывает ответ:

- `Features`: `bpm`, `bpm_confidence` (0..1), `beats_count`, `tempo_variation`, `onset_rate`, `key`, `scale`,
  `key_confidence`, `chords_changes_rate`, `chords_number_rate`, `danceability_dfa`,
  `dynamic_complexity_db`, `loudness_estimate_db`, `spectral_centroid_hz`, `spectral_rolloff_hz`,
  `spectral_flatness`, `spectral_complexity`, `zero_crossing_rate`, `dissonance`; из моделей —
  `danceability`, `acousticness`, `instrumentalness` с `features_scale: classifier_probability` (агрегатор
  держит их как источники, а не как `music.features`), `approachability`, `engagement`,
  `valence_deam` / `arousal_deam` (и `_emomusic`, `_muse`; шкала 1..9), `voice_share` (доля патчей с голосом).
- `Data`: `genres`, `subgenres` (с `parent`), `moods`, `instruments`, `vocals`, `tags`, `jamendo_genres`,
  `other_tags`, `classifiers`, `regressions`, `models`, `score_type`, `beats`, `rhythm`, `tonal`
  (профили, Camelot, HPCP), `chords`, `spectral`.
- `Embeddings`: по одному `audio` на extractor.

## 5. Конфигурация

| ENV | Default | Назначение |
|---|---:|---|
| `ESSENTIA_MODELS_DIR` | `/models/essentia` | папка с `.pb` + `.json` |
| `ESSENTIA_MODELS` | `all` | extractors: `all`, `none` или имена через запятую |
| `ESSENTIA_MODELS_REQUIRED` | `true` | `/ready` = 503, пока не загружена хотя бы одна модель; `false` — сервис готов и только с DSP |
| `ESSENTIA_TOP_TAGS` | `15` | длина списков тегов |
| `ESSENTIA_SKIP_HEADS` | `tonal_atonal` | головы, которые не загружаются, даже если лежат в папке |
| `MAX_UPLOAD_BYTES` | `209715200` | лимит тела |
| `MAX_AUDIO_SECONDS` | `1800` | лимит длительности |
| `MAX_CONCURRENT` | `1` | параллельные анализы в процессе |
| `ANALYSIS_TIMEOUT_SECONDS` | `300` | декодирование + анализ |
| `UPLOAD_TIMEOUT_SECONDS` | `120` | приём тела |
| `API_TOKEN` | пусто | bearer-токен |
| `SOURCE_URL` | пусто | ссылка на исходный код развёрнутой версии (AGPL), уходит в заголовке `Link` |
| `TEMP_DIR` | `/tmp` | временная папка запроса, удаляется после ответа |

Контейнер: non-root (10001), read-only root, tmpfs `/tmp`, без capabilities, том весов read-only.
Egress сервису не нужен: `compose.isolated.yaml` даёт сеть без внешнего маршрута.

## 6. Тесты

```sh
go test ./services/essentia/... ./internal/providers/local/ -run 'Essentia|Analyze|Ready|Busy|Schema|Oversize'
python -m pytest services/essentia/tests -q      # нужен fastapi, httpx, numpy, ffmpeg; essentia не нужна
ESSENTIA_URL=http://127.0.0.1:8091 python services/essentia/tests/smoke.py   # против живого сервиса
```

`tests/smoke.py` синтезирует аккорд ля минор с бочкой 120 BPM и проверяет на живом сервисе темп,
тональность, embeddings и коды ошибок. Музыка артистов в тестах не используется.

## 7. Лицензии

- **Essentia** — AGPL-3.0 (у MTG есть проприетарная лицензия). Сервис — отдельный процесс за HTTP; код
  сервера (`app/`) распространяется под AGPL-3.0-only (`LICENSE`), Go-клиент и CLI — MIT. При работе
  модифицированной AGPL-программы по сети нужно дать пользователям исходники развёрнутой версии
  (`SOURCE_URL`). Это не юридическое заключение.
- **Веса MTG** (все файлы каталога `download.py`) — **CC BY-NC-SA 4.0**: некоммерческое использование.
  Для коммерческой эксплуатации нужна проприетарная лицензия MTG
  (<https://essentia.upf.edu/models.html>, <https://www.upf.edu/web/mtg/contact>). Пока её нет, в
  коммерческом сервисе провайдер должен оставаться выключенным (`ESSENTIA_ENABLED=false`; AIR этого не проверяет),
  либо запускаться с `ESSENTIA_MODELS=none` и `ESSENTIA_MODELS_REQUIRED=false` (только DSP под AGPL).
- Веса в образ по умолчанию не входят и в репозитории не лежат.
- Модели обучены на Discogs-4M, MTG-Jamendo, MSD, DEAM, emoMusic, MuSe, AudioSet и внутренних коллекциях
  MTG. Сервис ничего не обучает и не дообучает и никуда не передаёт аудио.

Источники: <https://essentia.upf.edu/licensing_information.html>, <https://essentia.upf.edu/models.html>,
<https://pypi.org/project/essentia-tensorflow/2.1b6.dev1389/>, <https://github.com/MTG/essentia>.

## 8. Что проверено

Проверено нативно на macOS arm64 (Apple Silicon, Python 3.11, `essentia-tensorflow==2.1b6.dev1389`,
наборы `core` + `musicnn`), сервис вызывался Go-клиентом (`cmd/essentia`) на шести реальных треках
3–5.5 мин и на синтетике `tests/smoke.py`:

- 10–17 с на трек (из них модели 6–8 с, ритм 2.5–4 с), RSS процесса до ~1 ГБ, старт ~15 с;
- темп, тональность, аккорды, жанры, настроения и инструменты правдоподобны для каждого трека;
  инструментальный трек — `instrumental` 0.96 и `shares.voice` 0; треки с вокалом — `voice` 0.63–0.85;
  хаус-трек с редким вокалом — `instrumental` 0.89 при `shares.voice` 0.07;
- синтетика: 120 BPM и ля минор определяются точно, embeddings единичной длины.

Docker (образ `angelsyou/air-essentia:dev`, linux/amd64 под эмуляцией на Apple Silicon, 1.32 ГБ, сборка
~6 мин): контейнер с флагами из `compose.yaml` (non-root, read-only, tmpfs `/tmp`, `cap_drop: ALL`, том весов
read-only, `--memory 4g`) становится healthy, работает с `--network none`, ответы совпадают с нативными
(embeddings — до 1e-7, остальное — до округления float). Под эмуляцией трек идёт 35–55 с, пик памяти
контейнера ~3 ГБ; на настоящем x86_64 время не измерялось.

Не проверено:

- запуск на настоящем x86_64-хосте (только эмуляция amd64);
- `download.py` внутри контейнера: в момент проверки хост essentia.upf.edu не резолвился, веса в том
  скопированы из папки, куда тот же скрипт скачал их раньше нативно;
- наборы `maest` и `vggish`: URL отвечали 200, код загрузки общий, но сами модели не запускались;
- `ONNX`-путь не реализован, сравнение с ним не делалось;
- точность моделей на размеченных данных не измерялась — только здравый смысл на шести треках.

Убрано как недостоверное: `TuningFrequency` (на четырёх из шести треков один и тот же ответ 434.19 Гц)
и голова `tonal_atonal` (см. выше).

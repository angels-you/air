status: 🟢 worked — проверены обязательный запуск, единый результат и отправка waveform через NATS и gRPC
updated: 2026-12-16

# Structure Math

AIR запускает встроенный провайдер `structure-math` для каждого трека во всех профилях. Исключить его через `exclude` нельзя. При `options.structure=false` расчёт выполняется, а секции в отчёте скрыты. Отдельный контейнер и ключи не нужны.

- Математический анализ ждёт только завершения FFmpeg, если тот есть в плане. Он не зависит от ответа модели.
- До 600 с включительно приоритет в отчёте остаётся у выбранных в профиле моделей. Если они не вернули секции, AIR берёт результат `structure-math`. При ошибке модели статус отчёта может остаться `partial`.
- Свыше 600 с AIR пропускает SongFormer, All-In-One и Runpod Bundle до подготовки аудио. Пропуск Bundle относится ко всему запросу, включая остальные его модели.
- AIR публикует один блок `struct`. Действуют обычные правила повторной доставки по `job_id`.

## Запуск без аудиофайла

В Go создайте задание через `job := client.NewStructureJob(id, durationSeconds, waveform)`. Для gRPC вызовите `Analyze(ctx, job)` и прочитайте `result.Structure`. Для NATS подпишитесь через `SubscribeStruct` и вызовите `Send(ctx, job)`.

Пример для постоянной амплитуды с четырьмя пиками по 64.

```json
{
  "job_id": "sections-7001-1",
  "id": 7001,
  "waveform": "QEBAQA==",
  "technical": {"duration": 750.5},
  "options": {"profile": "custom", "providers": ["structure-math"]}
}
```

`waveform` повторяет формат Bee Result.Waveform. Это равномерные пики за всю запись, по одному байту от 0 до 255, в JSON используется Base64. Поле `technical.duration` задаёт полную длительность в секундах. Без URL и с единственным провайдером `structure-math` AIR пропускает загрузку, FFmpeg и сводку. В примере получатся две секции по 375,25 с.

Для заданий с URL длительность определяет FFprobe. Общий лимит загрузочного конвейера `AUDIO_MAX_DURATION` по умолчанию равен 1800 с. Отдельный запуск по огибающей от него не зависит. Провайдер отклоняет заведомо чрезмерное число секций, ориентируясь на 64 МиБ отчёта клиента gRPC.

## Источник и границы

Если пики не переданы или переданный SHA-256 расходится с хешем файла, AIR использует измерения громкости R128 из обычного прохода FFmpeg. Огибающая хранится в памяти и не попадает в JSON. При `technical=false` или повторном использовании измерений Bee этого прохода нет. В таких заданиях передавайте пики. При отсутствии обоих источников провайдер возвращает `invalid_audio`.

Алгоритм сглаживает уровни и ищет изменения через ED-PELT в перекрывающихся окнах. После уточнения границ и объединения коротких участков он делит длинные секции у локальных минимумов или поровну. Настройки `STRUCTURE_MATH_*` приведены в `cmd/.env.example`. По умолчанию минимум 15 с мягкий, максимум 590 с строгий.

Паузы от 0,5 с с амплитудой до 0,000001 и полностью нулевой сигнал получают метку `silence`. Остальные секции получают `unknown`. Точность зависит от частоты точек. По огибающей нельзя надёжно выделить куплеты и припевы. В JSON `structure.Result` поле `confidence` отсутствует, в общем отчёте AIR сохраняется штатное `confidence: null`. Время `processing_ms` меньше миллисекунды округляется вниз до нуля и опускается при сериализации `structure.Result`.

## Проверка

```sh
go test ./...
go vet ./...
go test ./services/structure-math -bench . -benchmem
AIR_BENCH_AUDIO=/path/to/track.flac go test ./internal/providers/local -run '^$' -bench '^BenchmarkStructureMath$' -benchmem
```

На Apple M1 Pro расчёт по огибающей реального трека 160,184 с с преобразованием в секции AIR занял 0,93 мс, 65 084 байта и 27 аллокаций. Подготовка огибающей вынесена за пределы замера. Для синтетического часового сигнала из 36 000 точек расчёт занял 26,45 мс, 2 070 514 байт и 138 аллокаций.

## Изменённые файлы

- Расчёт и зависимость — `services/structure-math/math.go`, `go.mod`, `go.sum`.
- Регистрация и настройки — `cmd/reporter/main.go`, `internal/config/config.go`, `cmd/.env.example`, `.dockerignore`.
- Вход и клиенты — `models/job.go`, `schemas/job.json`, `models/result.go`, `client/job.go`, `client/grpc/grpc.go`, `client/nats/nats.go`.
- Огибающая — `internal/audio/technical.go`, `models/technical.go`.
- Маршрутизация и результат — `internal/providers/local/structure_math.go`, `internal/providers/provider.go`, `internal/providers/registry.go`, `internal/providers/runner.go`, `internal/jobs/pipeline.go`, `internal/aggregate/aggregate.go`.
- Проверки — `client/grpc/grpc_test.go`, `client/nats/nats_test.go`, `cmd/reporter/bundle_live_test.go`, `services/structure-math/math_test.go`, `internal/providers/local/structure_math_test.go`, `internal/config/config_test.go`, `internal/jobs/structure_math_test.go`.

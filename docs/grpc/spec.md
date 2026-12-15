status: 🟢 worked — Local gRPC tests cover progress, cancellation, authorization and unary compatibility.
updated: 2026-12-15

# gRPC transport

AIR accepts one job per gRPC call. Both methods return a single complete
report. AnalyzeWithProgress streams optional progress events first.

# Decisions

Taken by the project owner on 2026-12-11.

- The service gets a gRPC server, the repository gets a Go client.
- Analyze returns the whole report in one message when the job ends.
- The streaming method was added on 2026-12-15. Neither method sends individual report parts.
- The instance that got the call runs the job itself. Nothing is published
  to NATS and no report is stored.
- A bearer token is required on every call.

# Contract

proto/air.proto, package air.v1, Go package github.com/angels-you/air/proto.

```proto
service Air {
  rpc Analyze(Job) returns (Report);
  rpc AnalyzeWithProgress(Job) returns (stream Event);
}

message Event {
  oneof value {
    bytes progress = 1;
    Report report = 2;
  }
}

message Job    { bytes json = 1; }  // models.Job
message Report { bytes json = 1; }  // models.Result
```

The job and the report are the same JSON as on NATS: models.Job in,
models.Result out. The token is the metadata
"authorization: Bearer <GRPC_TOKEN>".

# Answer

Schema 3 returns recognition as an array of candidates. Each candidate
identifies its provider and method. The Go client also reads schema 2
objects, including nested matches. Empty results decode to an empty list.
The protobuf envelope is unchanged.

A job that ran is always answered with its report, a failed one too: its
status is failed and its errors say why. This is the rule of the pipeline
and of the complete part on NATS.

A gRPC status is returned only when there is no report.

- Unauthenticated: no token or a wrong one.
- InvalidArgument: the job is not JSON of models.Job.
- Canceled, DeadlineExceeded: the caller left or its deadline passed
  before the job ended.
- Unavailable: the server is stopping.
- ResourceExhausted: the job message is larger than 1 MiB.
- Internal: the report could not be encoded.

# Behaviour

- Each progress event carries the JSON of models.Progress with job_id, id, updated, stage, progress and provider counts.
- The pipeline estimates progress from 0 to 100. A value of 100 includes failed jobs. Only the final report determines the outcome.
- PROGRESS_ENABLED=false suppresses progress on both transports. The stream still returns the final report.
- The job is validated and run by jobs.Pipeline.Process, the same path as
  a NATS delivery: schema, rules, download, plan, budget, providers,
  summary, cost, temp folder cleanup.
- An empty job_id or created is filled by the client, as Send of the NATS
  client does.
- A whole job is limited by REPORT_TIMEOUT.
- At most GRPC_JOBS jobs run at once. More calls wait for a slot.
- A caller that disconnects cancels its job. Temp files are removed.
- On shutdown running jobs get SHUTDOWN_TIMEOUT to end, then are cut. The
  server does not return before their temp folders are removed.
- There is no idempotency by job_id here: the same job sent twice is
  analyzed twice and paid twice. Use NATS when a job must survive a
  restart or a retry.
- The track id comes back exact: an integer as int64, a string as string.

# Configuration

```env
GRPC_PORT=
GRPC_TOKEN=
GRPC_JOBS=2
```

- GRPC_PORT: empty or 0 is no gRPC. It must differ from HEALTH_PORT and
  PORT.
- GRPC_TOKEN: required in every environment when GRPC_PORT is set. A
  secret: never logged, GRPC_TOKEN_FILE works as a Docker secret.
- GRPC_JOBS: jobs at once, at least 1.

The server speaks plain HTTP/2. TLS belongs to a proxy in front of it.

# Layout

- proto/: air.proto and the generated code, shared by both sides.
- internal/grpc/: the server.
- client/grpc/: the Go client, package airgrpc. The NATS client is its
  neighbour client/nats/, package airnats; client.NewJob serves both.
- internal/config/grpc.go: the GRPC_ keys.

# Client

```go
c, err := airgrpc.Dial("air:9090", false, os.Getenv("GRPC_TOKEN"))
if err != nil {
	return err
}
defer c.Close()

job := client.NewJob(12345, "https://storage.example.com/song.flac")
job.Artist, job.Title = "TFNY", "It's All Right"

res, err := c.Analyze(ctx, job)
// err: the call failed, there is no report
// res.Status: complete, partial or failed
```

- Dial(addr, tls, token, opts...): tls is false inside one network, true
  behind a TLS proxy.
- Analyze(ctx, job) returns *models.Result. Set a deadline on ctx not
  shorter than REPORT_TIMEOUT of the service plus the wait for a slot.
- AnalyzeWithProgress(ctx, job, callback) invokes callback with each models.Progress before returning the final *models.Result. Keep the callback short.
- A nil callback uses Analyze. The client also uses Analyze if the server returns Unimplemented before sending any events.
- The client never resubmits a job after receiving an event or losing a connection.
- A report can be large (embeddings): the client accepts messages up to
  64 MiB by default.

# Generation

```bash
make proto
```

Needs protoc, protoc-gen-go and protoc-gen-go-grpc. Never edit the
generated files.

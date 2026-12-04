package config

import (
	"errors"
	"strings"
	"time"
)

// NATS is the JetStream side: jobs on In (stream Stream, durable pull
// consumer Consumer shared by every instance), results on Out (stream
// StreamOut, job_id as the message id), progress on Progress (core NATS,
// optional), job state in the KV bucket KVBucket, large reports in the
// object store ObjectBucket.
type NATS struct {
	URL      string `env:"URL"`
	Token    string `env:"TOKEN"`
	User     string `env:"USER"`
	Password string `env:"PASSWORD"`
	Creds    string `env:"CREDS"`

	In       string `env:"IN"`
	Out      string `env:"OUT"`
	Progress string `env:"PROGRESS"`

	Stream    string `env:"STREAM"`     // jobs
	StreamOut string `env:"STREAM_OUT"` // results
	Consumer  string `env:"CONSUMER"`
	Queue     string `env:"QUEUE"` // name of the instance group in logs; the pull consumer is shared anyway

	Setup      bool          `env:"SETUP"` // make or update the streams and buckets at start
	MaxDeliver int           `env:"MAX_DELIVER"`
	AckWait    time.Duration `env:"ACK_WAIT"`

	RetryDelay    time.Duration `env:"RETRY_DELAY"`
	RetryMaxDelay time.Duration `env:"RETRY_MAX_DELAY"`

	KVBucket     string        `env:"KV_BUCKET"`
	KVTTL        time.Duration `env:"KV_TTL"`
	ObjectBucket string        `env:"OBJECT_BUCKET"`
	ObjectTTL    time.Duration `env:"OBJECT_TTL"`

	Storage         string        `env:"STORAGE"`
	Replicas        int           `env:"REPLICAS"`
	DuplicateWindow time.Duration `env:"DUPLICATE_WINDOW"`
	ResultTTL       time.Duration `env:"RESULT_TTL"`
	MaxPayload      int           `env:"MAX_PAYLOAD"` // bytes, 0: the server limit
}

// defaults of the specification.
func (a *NATS) defaults() {
	a.URL = "nats://nats:4222"
	a.In = "music.report.in"
	a.Out = "music.report.out"
	// Progress has no default: the events are sent only to a subject set in NATS_PROGRESS
	a.Stream = "REPORTER"
	a.StreamOut = "REPORTER_OUT"
	a.Consumer = "reporter"
	a.Queue = "reporter"
	a.Setup = true
	a.MaxDeliver = 5
	a.AckWait = 120 * time.Second
	a.RetryDelay = 15 * time.Second
	a.RetryMaxDelay = 10 * time.Minute
	a.KVBucket = "reporter_jobs"
	a.KVTTL = 7 * 24 * time.Hour
	a.ObjectBucket = "reporter_results"
	a.ObjectTTL = 7 * 24 * time.Hour
	a.Storage = "file"
	a.Replicas = 1
	a.DuplicateWindow = 2 * time.Hour
	a.ResultTTL = 7 * 24 * time.Hour
}

// validate checks the nats keys.
func (a *NATS) validate() (errs []error) {
	if a.URL == "" {
		errs = append(errs, errors.New("config: NATS_URL is required"))
	}

	subjects := []string{a.In, a.Out, a.Progress}
	for _, s := range subjects {
		if strings.ContainsAny(s, "*> \t") {
			errs = append(errs, errors.New("config: NATS_IN, NATS_OUT and NATS_PROGRESS must be plain subjects"))
			break
		}
	}

	switch {
	case a.In == "" || a.Out == "":
		errs = append(errs, errors.New("config: NATS_IN and NATS_OUT are required"))
	case a.In == a.Out || a.In == a.Progress || (a.Out == a.Progress && a.Out != ""):
		errs = append(errs, errors.New("config: NATS_IN, NATS_OUT and NATS_PROGRESS must differ"))
	}

	switch {
	case a.Stream == "" || a.StreamOut == "" || a.Consumer == "":
		errs = append(errs, errors.New("config: NATS_STREAM, NATS_STREAM_OUT and NATS_CONSUMER are required"))
	case a.Stream == a.StreamOut:
		errs = append(errs, errors.New("config: NATS_STREAM and NATS_STREAM_OUT must differ"))
	case strings.ContainsAny(a.Stream+a.StreamOut+a.Consumer, ".*> \t"):
		errs = append(errs, errors.New("config: stream and consumer names must not hold . * > or spaces"))
	}

	if a.KVBucket == "" || a.ObjectBucket == "" {
		errs = append(errs, errors.New("config: NATS_KV_BUCKET and NATS_OBJECT_BUCKET are required"))
	}

	if a.Token != "" && a.User != "" {
		errs = append(errs, errors.New("config: NATS_TOKEN and NATS_USER are exclusive"))
	}

	if a.MaxDeliver < 1 {
		errs = append(errs, errors.New("config: NATS_MAX_DELIVER must be at least 1"))
	}

	if a.AckWait < 3*time.Second {
		errs = append(errs, errors.New("config: NATS_ACK_WAIT must be at least 3s"))
	}

	if a.RetryDelay <= 0 || a.RetryMaxDelay < a.RetryDelay {
		errs = append(errs, errors.New("config: NATS_RETRY_DELAY must be positive and at most NATS_RETRY_MAX_DELAY"))
	}

	if a.Storage != "file" && a.Storage != "memory" {
		errs = append(errs, errors.New("config: NATS_STORAGE must be file or memory"))
	}

	if a.Replicas < 1 || a.Replicas > 5 {
		errs = append(errs, errors.New("config: NATS_REPLICAS must be within 1..5"))
	}

	if a.DuplicateWindow <= 0 {
		errs = append(errs, errors.New("config: NATS_DUPLICATE_WINDOW must be positive"))
	}

	if a.KVTTL < 0 || a.ObjectTTL < 0 || a.ResultTTL < 0 {
		errs = append(errs, errors.New("config: NATS_KV_TTL, NATS_OBJECT_TTL and NATS_RESULT_TTL must not be negative"))
	}

	return
}

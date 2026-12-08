package config

import (
	"errors"
	"strings"
	"time"

	"github.com/angels-you/air/models"
)

// NATS is the JetStream side: jobs on In (stream Stream, durable pull
// consumer Consumer shared by every instance), the parts of a report on
// the Result* subjects as they are ready, ResultComplete at the end
// (stream StreamOut, job_id and the part as the message id), progress on
// Progress (core NATS, optional), job state in the KV bucket KVBucket,
// stored reports and large parts in the object store ObjectBucket.
type NATS struct {
	URL      string `env:"URL"`
	Token    string `env:"TOKEN"`
	User     string `env:"USER"`
	Password string `env:"PASSWORD"`
	Creds    string `env:"CREDS"`

	In       string `env:"IN"`
	Progress string `env:"PROGRESS"`

	// the parts of a report, each on its subject as soon as it is ready
	ResultBase        string `env:"RESULT_BASE"`        // the file: format, loudness, quality
	ResultFingerprint string `env:"RESULT_FINGERPRINT"` // fingerprints, recognition, catalogs
	ResultTone        string `env:"RESULT_TONE"`        // bpm, key, features, spectrum
	ResultStruct      string `env:"RESULT_STRUCT"`      // sections of the track
	ResultLyrics      string `env:"RESULT_LYRICS"`      // the language and the words
	ResultGenres      string `env:"RESULT_GENRES"`      // genres
	ResultMood        string `env:"RESULT_MOOD"`        // moods, emotions, activities
	ResultSum         string `env:"RESULT_SUM"`         // descriptions of the summary
	ResultSimilar     string `env:"RESULT_SIMILAR"`     // similar artists and tracks
	ResultVectors     string `env:"RESULT_VECTORS"`     // embeddings
	ResultComplete    string `env:"RESULT_COMPLETE"`    // the end of the job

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
	a.In = "ai.air.in"
	for _, part := range append(append([]models.Part{}, models.Parts...), models.PartComplete) {
		*a.subject(part) = "ai.air.result." + string(part)
	}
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

// subject is the field of a part.
func (a *NATS) subject(part models.Part) *string {
	switch part {
	case models.PartBase:
		return &a.ResultBase
	case models.PartFingerprint:
		return &a.ResultFingerprint
	case models.PartTone:
		return &a.ResultTone
	case models.PartStruct:
		return &a.ResultStruct
	case models.PartLyrics:
		return &a.ResultLyrics
	case models.PartGenres:
		return &a.ResultGenres
	case models.PartMood:
		return &a.ResultMood
	case models.PartSum:
		return &a.ResultSum
	case models.PartSimilar:
		return &a.ResultSimilar
	case models.PartVectors:
		return &a.ResultVectors
	case models.PartComplete:
		return &a.ResultComplete
	}

	return new(string)
}

// Subject of a part (NATS_RESULT_<PART>); empty for an unknown part.
func (a *NATS) Subject(part models.Part) string {
	return *a.subject(part)
}

// Results are the subjects of every part, PartComplete last.
func (a *NATS) Results() []string {
	out := make([]string, 0, len(models.Parts)+1)
	for _, part := range models.Parts {
		out = append(out, a.Subject(part))
	}

	return append(out, a.Subject(models.PartComplete))
}

// validate checks the nats keys.
func (a *NATS) validate() (errs []error) {
	if a.URL == "" {
		errs = append(errs, errors.New("config: NATS_URL is required"))
	}

	results := a.Results()

	subjects := append([]string{a.In, a.Progress}, results...)
	for _, s := range subjects {
		if strings.ContainsAny(s, "*> \t") {
			errs = append(errs, errors.New("config: NATS_IN, NATS_PROGRESS and NATS_RESULT_* must be plain subjects"))
			break
		}
	}

	switch {
	case a.In == "":
		errs = append(errs, errors.New("config: NATS_IN is required"))
	case a.In == a.Progress:
		errs = append(errs, errors.New("config: NATS_IN and NATS_PROGRESS must differ"))
	}

	// every part on its own subject: a reader tells them apart by it
	seen := map[string]bool{a.In: true, a.Progress: true}
	for _, s := range results {
		if s == "" {
			errs = append(errs, errors.New("config: every NATS_RESULT_* subject is required"))
			break
		}
		if seen[s] {
			errs = append(errs, errors.New("config: NATS_RESULT_* subjects must differ from each other and from NATS_IN and NATS_PROGRESS: "+s))
			break
		}
		seen[s] = true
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

// Package client is the public Go client of AIR over NATS JetStream. It
// has two independent sides, both in the models of
// github.com/angels-you/air/models:
//
//	c, err := client.New(ctx, client.Config{URL: "nats://nats:4222"})
//	defer c.Close()
//
//	// 1. send a job and go on: nothing waits for the report
//	job := client.NewJob(12345, "https://storage.example.com/song.flac")
//	job.Artist, job.Title = "TFNY", "It's All Right"
//	err = c.Send(ctx, job)
//
//	// 2. elsewhere: every report as it is ready, the track id inside
//	err = c.Results(ctx, "backend", func(ctx context.Context, r *models.Result) error {
//		return save(r.ID, r) // r.ID is the track id of the job
//	})
//
//	// optional: progress events, the track id inside
//	// (Config.Progress must name the subject: it has no default)
//	stop, err := c.Progress(func(p models.Progress) { show(p.ID, p.Stage, p.Progress) })
//
// Results is a durable consumer: several instances with the same name
// share the reports, each is acked after the handler. A report too large
// for a NATS message comes as a reference: the client reads the full
// report from the NATS Object Store.
//
// Delivery is at-least-once: a handler can see a report twice and must
// be idempotent by Result.JobID.
package client

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/nats-io/nats.go"
	"github.com/nats-io/nats.go/jetstream"
	"github.com/nats-io/nuid"

	"github.com/angels-you/air/models"
)

// Errors of the client.
var (
	ErrNoURL      = errors.New("air client: the job has no url")
	ErrClosed     = errors.New("air client: closed")
	ErrDuplicate  = errors.New("air client: a job with this job_id was already published")
	ErrNoProgress = errors.New("air client: Config.Progress is empty: set the progress subject (NATS_PROGRESS of the service)")
)

// Config of the client. The zero value of every name is the default of
// AIR (the NATS_* keys of the service).
type Config struct {
	URL      string // nats://host:4222; used by New only
	Token    string
	User     string
	Password string
	Creds    string // path of a credentials file
	Name     string // connection name, default "air client"

	In        string // NATS_IN of the service, default ai.air.in
	Out       string // NATS_OUT of the service, default ai.air.out
	Progress  string // NATS_PROGRESS of the service; no default: Progress needs it set
	StreamOut string // NATS_STREAM_OUT, default REPORTER_OUT

	// PublishTimeout of one job publish, default 10s
	PublishTimeout time.Duration
}

// defaults fills the empty names.
func (a *Config) defaults() {
	if a.URL == "" {
		a.URL = nats.DefaultURL
	}
	if a.Name == "" {
		a.Name = "air client"
	}
	if a.In == "" {
		a.In = "ai.air.in"
	}
	if a.Out == "" {
		a.Out = "ai.air.out"
	}
	if a.StreamOut == "" {
		a.StreamOut = "REPORTER_OUT"
	}
	if a.PublishTimeout <= 0 {
		a.PublishTimeout = 10 * time.Second
	}
}

// Client publishes jobs and reads reports. Safe for concurrent use.
type Client struct {
	cfg Config
	nc  *nats.Conn
	js  jetstream.JetStream
	own bool // the connection was made by New and is closed by Close
}

// New connects to NATS (endless reconnects) and returns a client.
func New(ctx context.Context, cfg Config) (*Client, error) {
	cfg.defaults()

	opts := []nats.Option{
		nats.Name(cfg.Name),
		nats.MaxReconnects(-1),
		nats.ReconnectWait(2 * time.Second),
		nats.ReconnectJitter(500*time.Millisecond, 2*time.Second),
	}

	switch {
	case cfg.Token != "":
		opts = append(opts, nats.Token(cfg.Token))
	case cfg.User != "":
		opts = append(opts, nats.UserInfo(cfg.User, cfg.Password))
	}
	if cfg.Creds != "" {
		opts = append(opts, nats.UserCredentials(cfg.Creds))
	}
	if deadline, ok := ctx.Deadline(); ok {
		opts = append(opts, nats.Timeout(time.Until(deadline)))
	}

	nc, err := nats.Connect(cfg.URL, opts...)
	if err != nil {
		return nil, fmt.Errorf("air client: connect: %w", err)
	}

	c, err := Use(nc, cfg)
	if err != nil {
		nc.Close()
		return nil, err
	}

	c.own = true
	return c, nil
}

// Use makes a client on a connection of the caller; Close leaves that
// connection open. URL and the credentials of cfg are not used.
func Use(nc *nats.Conn, cfg Config) (*Client, error) {
	cfg.defaults()

	js, err := jetstream.New(nc)
	if err != nil {
		return nil, fmt.Errorf("air client: jetstream: %w", err)
	}

	return &Client{cfg: cfg, nc: nc, js: js}, nil
}

// URL is the server the client is connected to.
func (a *Client) URL() string { return a.nc.ConnectedUrl() }

// Close closes the connection made by New.
func (a *Client) Close() {
	if a.own && a.nc != nil {
		a.nc.Close()
	}
}

// NewJob is a job for the track id and its audio url, with a new job_id,
// the current time and the default options (everything asked for). The
// id comes back in Result.ID and Progress.ID. Always start from it or
// from models.DefaultOptions: the zero models.Options turns every block
// of the report off.
func NewJob(id int64, url string) *models.Job {
	return &models.Job{
		JobID:   nuid.Next(),
		ID:      id,
		URL:     url,
		Created: time.Now().Unix(),
		Options: models.DefaultOptions(),
	}
}

// Send publishes a job and returns when JetStream has stored it; it does
// not wait for the analysis: the report comes to Results. An
// empty job_id and created are filled in the job. job_id is the message
// id: a second publish of the same job_id inside the duplicate window of
// the stream is not stored again and returns ErrDuplicate (the first one
// is still processed).
func (a *Client) Send(ctx context.Context, job *models.Job) error {
	if job == nil || strings.TrimSpace(job.URL) == "" {
		return ErrNoURL
	}
	if a.nc == nil || a.nc.IsClosed() {
		return ErrClosed
	}

	if job.JobID == "" {
		job.JobID = nuid.Next()
	}
	if job.Created == 0 {
		job.Created = time.Now().Unix()
	}

	data, err := json.Marshal(job)
	if err != nil {
		return fmt.Errorf("air client: job json: %w", err)
	}

	ctx, cancel := context.WithTimeout(ctx, a.cfg.PublishTimeout)
	defer cancel()

	ack, err := a.js.Publish(ctx, a.cfg.In, data, jetstream.WithMsgID(job.JobID))
	if err != nil {
		return fmt.Errorf("air client: publish %s (is the service running with its stream?): %w", a.cfg.In, err)
	}
	if ack.Duplicate {
		return ErrDuplicate
	}

	return nil
}

// Decode turns a message of the result subject into a report. When the
// message is a reference (Result.Object), the full report is read from
// the object store and checked against its sha256; the reference stays
// in Result.Object.
func (a *Client) Decode(ctx context.Context, data []byte) (*models.Result, error) {
	var res models.Result

	err := json.Unmarshal(data, &res)
	if err != nil {
		return nil, fmt.Errorf("air client: report json: %w", err)
	}

	if res.Object == nil {
		return &res, nil
	}

	ref := res.Object

	store, err := a.js.ObjectStore(ctx, ref.Bucket)
	if err != nil {
		return &res, fmt.Errorf("air client: object store %s: %w", ref.Bucket, err)
	}

	full, err := store.GetBytes(ctx, ref.Name)
	if err != nil {
		return &res, fmt.Errorf("air client: large report %s (expired?): %w", ref.Name, err)
	}

	if ref.SHA256 != "" {
		sum := sha256.Sum256(full)
		if hex.EncodeToString(sum[:]) != ref.SHA256 {
			// a redelivery rewrote the object: the stored one is the newest report
			var newer models.Result
			if json.Unmarshal(full, &newer) != nil || newer.JobID != res.JobID {
				return &res, fmt.Errorf("air client: large report %s does not match its checksum", ref.Name)
			}
		}
	}

	var out models.Result
	err = json.Unmarshal(full, &out)
	if err != nil {
		return &res, fmt.Errorf("air client: large report json: %w", err)
	}

	out.Object = ref
	return &out, nil
}

// Progress calls fn with the progress events of every job until stop is
// called; Progress.ID is the track id, Progress.JobID the job. Events are
// plain NATS messages: approximate, monotonic per job, lost while
// disconnected, and sent only when the service has progress enabled.
func (a *Client) Progress(fn func(models.Progress)) (stop func(), err error) {
	if a.cfg.Progress == "" {
		return nil, ErrNoProgress
	}

	sub, err := a.nc.Subscribe(a.cfg.Progress, func(m *nats.Msg) {
		var p models.Progress
		if json.Unmarshal(m.Data, &p) == nil && p.JobID != "" {
			fn(p)
		}
	})
	if err != nil {
		return nil, fmt.Errorf("air client: progress %s: %w", a.cfg.Progress, err)
	}

	return func() { sub.Unsubscribe() }, nil
}

// Results reads every report with a durable consumer named durable and
// calls handler for each, until ctx ends; Result.ID is the track id of
// the job. Instances with the same durable
// share the reports. A report is acked when handler returns nil and
// redelivered after a delay when it returns an error or the full report
// of a reference cannot be read; a message that is not a report is
// dropped. Reading starts from the oldest report the stream holds the
// first time the durable is made, then continues where it stopped.
func (a *Client) Results(ctx context.Context, durable string, handler func(context.Context, *models.Result) error) error {
	if durable == "" {
		return errors.New("air client: Results needs a durable name")
	}

	cons, err := a.js.CreateOrUpdateConsumer(ctx, a.cfg.StreamOut, jetstream.ConsumerConfig{
		Durable:       durable,
		Description:   "AIR reports reader",
		FilterSubject: a.cfg.Out,
		AckPolicy:     jetstream.AckExplicitPolicy,
		AckWait:       time.Minute,
		MaxDeliver:    -1,
	})
	if err != nil {
		return fmt.Errorf("air client: consumer %s on %s: %w", durable, a.cfg.StreamOut, err)
	}

	it, err := cons.Messages()
	if err != nil {
		return fmt.Errorf("air client: consumer %s: %w", durable, err)
	}
	defer it.Stop()

	done := make(chan struct{})
	defer close(done)
	go func() {
		select {
		case <-ctx.Done():
			it.Stop()
		case <-done:
		}
	}()

	for {
		msg, err := it.Next()
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return fmt.Errorf("air client: consumer %s: %w", durable, err)
		}

		var head struct {
			JobID string `json:"job_id"`
		}
		if json.Unmarshal(msg.Data(), &head) != nil || head.JobID == "" {
			msg.Term()
			continue
		}

		res, err := a.Decode(ctx, msg.Data())
		if err == nil {
			err = handler(ctx, res)
		}
		if err != nil {
			msg.NakWithDelay(10 * time.Second)
			continue
		}

		msg.Ack()
	}
}

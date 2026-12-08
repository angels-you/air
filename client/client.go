// Package client is the public Go client of AIR over NATS JetStream. It
// has two independent sides, both in the models of
// github.com/angels-you/air/models:
//
//	c, err := client.New(ctx, client.Config{URL: "nats://nats:4222", Durable: "backend"})
//	defer c.Close()
//
//	// 1. send a job with the track id and forget it: nothing waits
//	job := client.NewJob(12345, "https://storage.example.com/song.flac")
//	job.Artist, job.Title = "TFNY", "It's All Right"
//	err = c.Send(ctx, job)
//
//	// 2. elsewhere: the report comes in parts, each as soon as it is
//	// ready and each with the track id of the job in ID
//	stop, err := c.SubscribeBase(func(v models.ResultBase) { save(v.ID, v.Technical) })
//	stop, err = c.SubscribeGenres(func(v models.ResultGenres) { save(v.ID, v.Genres) })
//	stop, err = c.SubscribeComplete(func(v models.ResultComplete) { done(v.ID, v.Status) })
//
// The parts and their subjects (Config.Subjects, NATS_RESULT_* of the
// service):
//
//	SubscribeBase         ai.air.result.base         the file: format, loudness, quality
//	SubscribeFingerprint  ai.air.result.fingerprint  fingerprints, recognition, catalogs
//	SubscribeTone         ai.air.result.tone         bpm, key, features, spectrum
//	SubscribeStruct       ai.air.result.struct       sections of the track, its beat grid
//	SubscribeLyrics       ai.air.result.lyrics       the language, the words, the stems
//	SubscribeGenres       ai.air.result.genres       genres
//	SubscribeMood         ai.air.result.mood         moods, emotions, activities
//	SubscribeSum          ai.air.result.sum          descriptions of the summary
//	SubscribeSimilar      ai.air.result.similar      similar artists and tracks
//	SubscribeVectors      ai.air.result.vectors      embeddings of the audio
//	SubscribeComplete     ai.air.result.complete     the end of the job: status, cost
//
// Every part of a job comes once, whatever happened: its Status tells
// complete, partial, failed or skipped. The parts of a job come in no
// fixed order, except that complete is the last: it ends the job, and
// there is no other final message. An integer id comes back as an int64,
// a string id as a string.
//
// With Config.Durable the subscriptions are durable consumers: instances
// with the same name share the parts, each part is acked after the
// handler returns and reading continues where it stopped. Without it a
// subscription sees only what is published while it is open.
//
// Progress events are optional (Config.Progress must name the subject: it
// has no default):
//
//	stop, err := c.Progress(func(p models.Progress) { show(p.ID, p.Stage, p.Progress) })
//
// A part too large for a NATS message comes as a reference: the client
// reads it from the NATS Object Store before the handler is called.
//
// Delivery is at-least-once: a handler can see a part twice and must be
// idempotent by JobID and the part.
package client

import (
	"context"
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
	Progress  string // NATS_PROGRESS of the service; no default: Progress needs it set
	StreamOut string // NATS_STREAM_OUT, the stream of the parts, default REPORTER_OUT

	// Subjects of the parts when the service has its own (NATS_RESULT_*);
	// the default of a part is ai.air.result.<part>
	Subjects map[models.Part]string

	// Durable names the readers of the parts (Subscribe*): instances with
	// the same name share them and go on where they stopped. Empty: a
	// subscription sees only the parts published while it is open
	Durable string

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
	if a.StreamOut == "" {
		a.StreamOut = "REPORTER_OUT"
	}
	if a.PublishTimeout <= 0 {
		a.PublishTimeout = 10 * time.Second
	}
}

// Client publishes jobs and reads their results. Safe for concurrent use.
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

// NewJob is a job for the track id (an integer or a string) and its audio
// url, with a new job_id, the current time and the default options
// (everything asked for). The id comes back in every part of the report
// and in Progress.ID. Always start from it or from
// models.DefaultOptions: the zero models.Options turns every block of the
// report off.
func NewJob(id any, url string) *models.Job {
	return &models.Job{
		JobID:   nuid.Next(),
		ID:      id,
		URL:     url,
		Created: time.Now().Unix(),
		Options: models.DefaultOptions(),
	}
}

// Send publishes a job and returns when JetStream has stored it; it does
// not wait for the analysis: the report comes in parts to the Subscribe*
// handlers. An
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

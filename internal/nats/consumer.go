// Package nats is the JetStream side of AIR: one durable pull consumer
// shared by every instance on NATS_IN, results on NATS_OUT, progress on
// NATS_PROGRESS, job locks and stored reports in KV and the object store.
package nats

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math/rand/v2"
	"sync"
	"time"

	natsgo "github.com/nats-io/nats.go"
	"github.com/nats-io/nats.go/jetstream"

	"github.com/angels-you/air/internal/config"
	"github.com/angels-you/air/internal/metrics"
	"github.com/angels-you/air/internal/storage"
	"github.com/angels-you/air/models"
)

// Delivery is one job handed to the processor.
type Delivery struct {
	Job      *models.Job
	Raw      []byte                // the message, for the schema check
	Attempt  int                   // 1 for the first delivery
	Last     bool                  // no delivery follows a retryable failure
	Progress func(models.Progress) // optional events; never blocks
}

// Processor turns a job into its report (jobs.Pipeline).
type Processor interface {
	Process(ctx context.Context, d *Delivery) *models.Result
}

// Consumer pulls jobs and publishes one report per job.
//
// A delivery ends one of these ways:
//
//	stored report     a report of the job exists (an earlier delivery published it or
//	                  crashed after saving it): published again without analysis, acked
//	locked            another live instance runs the same job_id: nak with a delay
//	final report      saved, published (confirmed by JetStream, message id job_id), acked
//	retryable failure no report, nak with exponential backoff and jitter while
//	                  deliveries remain (NATS_MAX_DELIVER); the last one is final
//	unfinished on stop nak at once: another instance takes it
//	unreadable        a message without a job_id is terminated and logged
//
// Delivery is at least once. Paid provider results are stored as they
// finish and reused by the next delivery of the same file, so a crash
// does not pay twice for them; a request in flight during a crash may
// still be billed twice. The result stream drops a second report with the
// same job_id within NATS_DUPLICATE_WINDOW; consumers should still
// deduplicate by job_id.
type Consumer struct {
	cfg     config.NATS
	worker  string
	log     *slog.Logger
	metrics *metrics.Metrics
	nc      *natsgo.Conn
	js      jetstream.JetStream
	cons    jetstream.Consumer
	store   *storage.Store

	progress bool
	slots    chan struct{}
	jobs     sync.WaitGroup
}

// Open connects (reconnecting forever after), makes or checks the
// streams, the consumer and the buckets.
func Open(ctx context.Context, cfg config.NATS, worker string, progress bool, log *slog.Logger, m *metrics.Metrics) (*Consumer, error) {
	a := &Consumer{cfg: cfg, worker: worker, log: log, metrics: m, progress: progress}

	nc, err := natsgo.Connect(cfg.URL, a.options()...)
	if err != nil {
		return nil, fmt.Errorf("nats: connect: %w", err)
	}
	a.nc = nc

	err = a.setup(ctx)
	if err != nil {
		nc.Close()
		return nil, err
	}

	return a, nil
}

// Store is the job state (the runner reuses paid results through it).
func (a *Consumer) Store() *storage.Store { return a.store }

// options: a name, endless reconnects, the credentials, logged events.
func (a *Consumer) options() []natsgo.Option {
	opts := []natsgo.Option{
		natsgo.Name("air " + a.worker),
		natsgo.MaxReconnects(-1),
		natsgo.ReconnectWait(2 * time.Second),
		natsgo.ReconnectJitter(500*time.Millisecond, 2*time.Second),
		natsgo.RetryOnFailedConnect(true),
		natsgo.DisconnectErrHandler(func(_ *natsgo.Conn, err error) {
			if err != nil {
				a.log.Warn("nats: disconnected", "error", err.Error())
			}
		}),
		natsgo.ReconnectHandler(func(*natsgo.Conn) { a.log.Info("nats: reconnected") }),
	}

	switch {
	case a.cfg.Token != "":
		opts = append(opts, natsgo.Token(a.cfg.Token))
	case a.cfg.User != "":
		opts = append(opts, natsgo.UserInfo(a.cfg.User, a.cfg.Password))
	}

	if a.cfg.Creds != "" {
		opts = append(opts, natsgo.UserCredentials(a.cfg.Creds))
	}

	return opts
}

// setup makes the streams and buckets (NATS_SETUP) and the consumer.
func (a *Consumer) setup(ctx context.Context) error {
	js, err := jetstream.New(a.nc)
	if err != nil {
		return fmt.Errorf("nats: jetstream: %w", err)
	}
	a.js = js

	if a.cfg.Setup {
		err = a.streams(ctx)
		if err != nil {
			return err
		}
	}

	a.store, err = storage.Open(ctx, js, storage.Config{
		KVBucket: a.cfg.KVBucket, KVTTL: a.cfg.KVTTL,
		ObjectBucket: a.cfg.ObjectBucket, ObjectTTL: a.cfg.ObjectTTL,
		Storage: a.cfg.Storage, Replicas: a.cfg.Replicas, Setup: a.cfg.Setup,
	})
	if err != nil {
		return err
	}

	// AIR counts deliveries itself (MaxDeliver -1) to publish a final
	// failure on the last one
	a.cons, err = js.CreateOrUpdateConsumer(ctx, a.cfg.Stream, jetstream.ConsumerConfig{
		Durable:       a.cfg.Consumer,
		Description:   "AIR reporter instances (" + a.cfg.Queue + ")",
		FilterSubject: a.cfg.In,
		AckPolicy:     jetstream.AckExplicitPolicy,
		AckWait:       a.cfg.AckWait,
		MaxDeliver:    -1,
		MaxAckPending: 1000,
	})
	if err != nil {
		return fmt.Errorf("nats: consumer %s on %s: %w", a.cfg.Consumer, a.cfg.Stream, err)
	}

	return nil
}

// streams makes or updates the job and result streams.
func (a *Consumer) streams(ctx context.Context) error {
	storage := jetstream.FileStorage
	if a.cfg.Storage == "memory" {
		storage = jetstream.MemoryStorage
	}

	_, err := a.js.CreateOrUpdateStream(ctx, jetstream.StreamConfig{
		Name:        a.cfg.Stream,
		Description: "AIR jobs",
		Subjects:    []string{a.cfg.In},
		Retention:   jetstream.WorkQueuePolicy,
		Storage:     storage,
		Replicas:    a.cfg.Replicas,
		Duplicates:  a.cfg.DuplicateWindow,
	})
	if err != nil {
		return fmt.Errorf("nats: stream %s of %s (another stream may hold the subject): %w", a.cfg.Stream, a.cfg.In, err)
	}

	_, err = a.js.CreateOrUpdateStream(ctx, jetstream.StreamConfig{
		Name:        a.cfg.StreamOut,
		Description: "AIR reports",
		Subjects:    []string{a.cfg.Out},
		Retention:   jetstream.LimitsPolicy,
		Storage:     storage,
		Replicas:    a.cfg.Replicas,
		MaxAge:      a.cfg.ResultTTL,
		Duplicates:  a.cfg.DuplicateWindow,
	})
	if err != nil {
		return fmt.Errorf("nats: stream %s of %s (another stream may hold the subject): %w", a.cfg.StreamOut, a.cfg.Out, err)
	}

	return nil
}

// Ready reports the connection (readiness).
func (a *Consumer) Ready(ctx context.Context) error {
	s := a.nc.Status()
	if s != natsgo.CONNECTED {
		return fmt.Errorf("nats: %s", s)
	}

	return nil
}

// Run pulls jobs for p, concurrency at once, until ctx is done; then the
// running jobs get shutdown to finish, the rest are cancelled and nak'ed.
// jobTimeout bounds every job. Run closes the connection.
func (a *Consumer) Run(ctx context.Context, p Processor, concurrency int, jobTimeout, shutdown time.Duration) {
	a.slots = make(chan struct{}, concurrency)
	work, cancel := context.WithCancel(context.Background())
	defer cancel()

	a.log.Info("nats: pulling", "stream", a.cfg.Stream, "subject", a.cfg.In, "consumer", a.cfg.Consumer, "concurrency", concurrency)
	for a.pull(ctx, work, p, jobTimeout) {
	}

	done := make(chan struct{})
	go func() {
		a.jobs.Wait()
		close(done)
	}()

	t := time.NewTimer(shutdown)
	defer t.Stop()

	select {
	case <-done:
	case <-t.C:
		a.log.Warn("nats: shutdown timeout, cancelling the running jobs", "shutdown", shutdown.String())
		cancel()
		<-done
	}

	err := a.nc.Flush()
	if err != nil {
		a.log.Warn("nats: flush", "error", err.Error())
	}

	a.nc.Close()
	a.log.Info("nats: stopped")
}

// pull takes one message once a slot is free; false when ctx is done.
func (a *Consumer) pull(ctx, work context.Context, p Processor, jobTimeout time.Duration) bool {
	select {
	case a.slots <- struct{}{}:
	case <-ctx.Done():
		return false
	}

	msg, err := a.cons.Next(jetstream.FetchContext(ctx))
	if err == nil {
		a.jobs.Add(1)
		go a.handle(work, msg, p, jobTimeout)
		return true
	}

	<-a.slots
	switch {
	case ctx.Err() != nil:
		return false
	case errors.Is(err, natsgo.ErrTimeout), errors.Is(err, jetstream.ErrNoMessages):
		return true
	}

	// NATS is away: no busy loop while it reconnects
	a.log.Warn("nats: pull", "error", err.Error())

	t := time.NewTimer(2 * time.Second)
	defer t.Stop()

	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}

// handle runs one delivery.
func (a *Consumer) handle(work context.Context, msg jetstream.Msg, p Processor, jobTimeout time.Duration) {
	defer a.jobs.Done()
	defer func() { <-a.slots }()

	meta, err := msg.Metadata()
	if err != nil {
		a.log.Error("nats: message without metadata, terminated", "error", err.Error())
		a.settle(msg.Term(), "term", "")
		return
	}

	if meta.NumDelivered > 1 && a.metrics != nil {
		a.metrics.Redelivered()
	}

	// never logged as is: it holds a presigned url
	j, ok := a.decode(msg)
	if !ok {
		return
	}

	log := a.log.With("job_id", j.JobID, "delivered", meta.NumDelivered)

	// a report exists: send it again, no new paid analysis
	if a.republish(work, msg, j.JobID, log) {
		return
	}

	lock, err := a.store.Lock(work, j.JobID, a.worker, 3*a.cfg.AckWait)
	if errors.Is(err, storage.ErrLocked) {
		log.Info("nats: the job runs on another instance, later")
		a.settle(msg.NakWithDelay(a.cfg.AckWait), "nak", j.JobID)
		return
	}
	if err != nil {
		log.Warn("nats: lock", "error", err.Error())
		a.settle(msg.NakWithDelay(a.backoff(meta.NumDelivered)), "nak", j.JobID)
		return
	}
	defer lock.Release(context.WithoutCancel(work))

	ctx, cancel := context.WithTimeout(work, jobTimeout)
	stop := make(chan struct{})
	go a.keepAlive(ctx, msg, lock, stop, cancel, log)

	last := meta.NumDelivered >= uint64(a.cfg.MaxDeliver)
	res := p.Process(ctx, &Delivery{
		Job:      j,
		Raw:      msg.Data(),
		Attempt:  int(meta.NumDelivered),
		Last:     last,
		Progress: a.progressFunc(j),
	})

	close(stop)
	cancel()

	switch {
	case work.Err() != nil:
		log.Warn("nats: unfinished at shutdown, back to the queue")
		a.settle(msg.Nak(), "nak", j.JobID)
	case res == nil:
		log.Error("nats: no report")
		a.settle(msg.NakWithDelay(a.backoff(meta.NumDelivered)), "nak", j.JobID)
	case res.Retryable && !last:
		delay := a.backoff(meta.NumDelivered)
		log.Info("nats: retry later", "delay_ms", delay.Milliseconds())
		a.settle(msg.NakWithDelay(delay), "nak", j.JobID)
	default:
		a.report(msg, res, meta.NumDelivered, log)
	}
}

// decode reads the job. A message that is not json or has no job_id is
// terminated: nobody to answer. One with a job_id that does not fit the
// model is answered with invalid_job. A readable job is returned even
// when invalid: the pipeline validates it.
func (a *Consumer) decode(msg jetstream.Msg) (*models.Job, bool) {
	var j models.Job

	err := json.Unmarshal(msg.Data(), &j)
	if err == nil && j.JobID != "" {
		return &j, true
	}

	// the ids alone; a wrong id type must not hide the job_id
	var head struct {
		JobID string `json:"job_id"`
		ID    any    `json:"id"`
		UID   any    `json:"uid"`
	}
	herr := json.Unmarshal(msg.Data(), &head)

	if herr == nil && head.JobID != "" {
		now := time.Now().Unix()
		res := &models.Result{
			SchemaVersion: models.SchemaVersion, JobID: head.JobID, ID: number(head.ID), UID: number(head.UID),
			Status: models.StatusFailed, Kind: "music_report", Started: now, Finished: now,
			Warnings: []string{},
			Errors:   []*models.ProviderError{models.NewError(models.CodeInvalidJob, "the job does not match the model", false, nil)},
		}
		a.log.Warn("nats: invalid job", "job_id", head.JobID)
		a.report(msg, res, 1, a.log.With("job_id", head.JobID))
		return nil, false
	}

	a.log.Warn("nats: unreadable job, terminated", "bytes", len(msg.Data()))
	a.settle(msg.Term(), "term", "")
	return nil, false
}

// number is an id when it is one.
func number(v any) int64 {
	f, ok := v.(float64)
	if !ok || f != float64(int64(f)) {
		return 0
	}

	return int64(f)
}

// republish sends a stored report; false when none is stored.
func (a *Consumer) republish(ctx context.Context, msg jetstream.Msg, jobID string, log *slog.Logger) bool {
	data, err := a.store.LoadReport(ctx, jobID)
	if err != nil {
		if !errors.Is(err, storage.ErrNotFound) {
			log.Warn("nats: stored report", "error", err.Error())
		}
		return false
	}

	// the stored report may be larger than a message
	if len(data) > a.maxPayload() {
		var res models.Result
		if json.Unmarshal(data, &res) != nil {
			return false
		}
		data, _ = json.Marshal(res.Stub(a.store.Ref(jobID, data)))
	}

	log.Info("nats: report already made, published again without analysis")
	if a.metrics != nil {
		a.metrics.Republished()
	}

	a.publish(msg, jobID, data, 1, log)
	return true
}

// report saves and publishes the final report, then acks.
func (a *Consumer) report(msg jetstream.Msg, res *models.Result, delivered uint64, log *slog.Logger) {
	ctx, cancel := context.WithTimeout(context.Background(), a.cfg.AckWait)
	defer cancel()

	data, err := json.Marshal(res)
	if err != nil {
		log.Error("nats: report json", "error", err.Error())
		a.settle(msg.Term(), "term", res.JobID)
		return
	}

	max := a.maxPayload()
	if res.Large {
		max = 0 // large embeddings: always through the object store
	}
	if len(data) > max && res.Shrink() {
		data, _ = json.Marshal(res)
	}

	// kept for republishing; the reference of a large report
	ref, serr := a.store.SaveReport(ctx, res.JobID, data)
	if serr != nil {
		log.Warn("nats: report not stored", "error", serr.Error())
	}

	if len(data) > max {
		if ref == nil {
			// not stored and too large: an explicit size failure
			fail := res.Stub(nil)
			fail.Status = models.StatusFailed
			fail.Errors = append(fail.Errors, models.NewError(models.CodePayloadTooLarge,
				fmt.Sprintf("the report has %d bytes, the NATS limit is %d and the object store failed", len(data), max), false, nil))
			data, _ = json.Marshal(fail)
		} else {
			log.Info("nats: large report in the object store", "bytes", len(data), "object", ref.Name)
			data, _ = json.Marshal(res.Stub(ref))
		}
	}

	if a.publish(msg, res.JobID, data, delivered, log) {
		a.store.Forget(ctx, res.JobID, providerNames(res))
	}
}

// publish sends data with job_id as the message id and acks after the
// confirmation; an unconfirmed publish leaves the job to a redelivery.
func (a *Consumer) publish(msg jetstream.Msg, jobID string, data []byte, delivered uint64, log *slog.Logger) bool {
	ctx, cancel := context.WithTimeout(context.Background(), a.cfg.AckWait)
	defer cancel()

	ack, err := a.js.Publish(ctx, a.cfg.Out, data, jetstream.WithMsgID(jobID))
	if err != nil {
		log.Warn("nats: report not published, retry later", "error", err.Error())
		a.settle(msg.NakWithDelay(a.backoff(delivered)), "nak", jobID)
		return false
	}

	if ack.Duplicate {
		log.Info("nats: report already in the stream")
	}

	a.settle(msg.DoubleAck(ctx), "ack", jobID)
	return true
}

// maxPayload is NATS_MAX_PAYLOAD or the server limit, minus headers.
func (a *Consumer) maxPayload() int {
	server := int(a.nc.MaxPayload())
	if a.cfg.MaxPayload > 0 && (server <= 0 || a.cfg.MaxPayload < server) {
		return a.cfg.MaxPayload
	}

	return server - 1024
}

// providerNames of a report.
func providerNames(res *models.Result) []string {
	out := make([]string, 0, len(res.Providers))
	for name := range res.Providers {
		out = append(out, name)
	}

	return out
}

// settle logs a failed ack, nak or term.
func (a *Consumer) settle(err error, what, jobID string) {
	if err != nil {
		a.log.Warn("nats: "+what+" failed, the message comes back after the ack wait", "job_id", jobID, "error", err.Error())
	}
}

// keepAlive marks the message in progress and extends the lock every
// AckWait / 3; a lost lock cancels the job (another instance owns it).
func (a *Consumer) keepAlive(ctx context.Context, msg jetstream.Msg, lock *storage.Lock, stop <-chan struct{}, cancel context.CancelFunc, log *slog.Logger) {
	t := time.NewTicker(a.cfg.AckWait / 3)
	defer t.Stop()

	for {
		select {
		case <-stop:
			return
		case <-t.C:
			err := msg.InProgress()
			if err != nil {
				log.Warn("nats: in progress", "error", err.Error())
			}

			err = lock.Refresh(ctx, 3*a.cfg.AckWait)
			if err != nil && ctx.Err() == nil && a.nc.Status() == natsgo.CONNECTED {
				log.Error("nats: job lock lost, cancelling", "error", err.Error())
				cancel()
				return
			}
		}
	}
}

// backoff is the nak delay after delivery n: RetryDelay × 2^(n−1) with
// ±25 % jitter, at most RetryMaxDelay.
func (a *Consumer) backoff(n uint64) time.Duration {
	d := a.cfg.RetryDelay
	for i := uint64(1); i < n && d < a.cfg.RetryMaxDelay; i++ {
		d *= 2
	}
	d = min(d, a.cfg.RetryMaxDelay)

	jitter := time.Duration(rand.Int64N(int64(d)/2+1)) - d/4
	return max(time.Second, min(d+jitter, a.cfg.RetryMaxDelay))
}

// progressFunc publishes monotonic progress events on core NATS; nil
// when disabled.
func (a *Consumer) progressFunc(j *models.Job) func(models.Progress) {
	if !a.progress || a.cfg.Progress == "" {
		return nil
	}

	var mu sync.Mutex
	last := -1

	return func(p models.Progress) {
		mu.Lock()
		defer mu.Unlock()

		if p.Progress < last {
			p.Progress = last
		}
		last = p.Progress

		p.JobID, p.ID, p.Updated = j.JobID, j.ID, time.Now().Unix()
		data, _ := json.Marshal(p)
		a.nc.Publish(a.cfg.Progress, data)
	}
}

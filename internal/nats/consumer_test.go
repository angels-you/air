package nats

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	natsgo "github.com/nats-io/nats.go"
	"github.com/nats-io/nats.go/jetstream"

	"github.com/angels-you/air/internal/config"
	"github.com/angels-you/air/internal/metrics"
	"github.com/angels-you/air/internal/natstest"
	"github.com/angels-you/air/models"
)

// scripted answers by job id and counts the calls.
type scripted struct {
	mu    sync.Mutex
	calls map[string]int
	fn    func(d *Delivery, call int) *models.Result
}

func (a *scripted) Process(ctx context.Context, d *Delivery) *models.Result {
	a.mu.Lock()
	if a.calls == nil {
		a.calls = map[string]int{}
	}
	a.calls[d.Job.JobID]++
	n := a.calls[d.Job.JobID]
	a.mu.Unlock()

	if d.Progress != nil {
		d.Progress(models.Progress{Stage: "analyzing", Progress: 50})
		d.Progress(models.Progress{Stage: "analyzing", Progress: 10}) // must not go back
	}

	return a.fn(d, n)
}

func (a *scripted) count(id string) int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.calls[id]
}

func result(d *Delivery, status models.Status) *models.Result {
	return &models.Result{SchemaVersion: 1, JobID: d.Job.JobID, ID: d.Job.ID, Status: status, Warnings: []string{}}
}

type env struct {
	url  string
	cfg  config.NATS
	m    *metrics.Metrics
	nc   *natsgo.Conn
	js   jetstream.JetStream
	out  chan *models.Result
	prog chan models.Progress
}

func start(t *testing.T, p Processor, mutate func(*config.NATS)) *env {
	t.Helper()
	cfg := config.Defaults().NATS
	cfg.URL = natstest.Server(t)
	cfg.Storage = "memory"
	cfg.AckWait = 3 * time.Second
	cfg.Progress = "music.report.progress" // no default: set like NATS_PROGRESS
	cfg.RetryDelay = 100 * time.Millisecond
	cfg.RetryMaxDelay = time.Second
	cfg.MaxDeliver = 3
	if mutate != nil {
		mutate(&cfg)
	}

	e := &env{url: cfg.URL, cfg: cfg, m: &metrics.Metrics{}, out: make(chan *models.Result, 20), prog: make(chan models.Progress, 20)}
	log := slog.New(slog.NewTextHandler(io.Discard, nil))

	ctx, cancel := context.WithCancel(context.Background())
	c, err := Open(ctx, cfg, "test", true, log, e.m)
	if err != nil {
		t.Fatal(err)
	}

	e.nc, _ = natsgo.Connect(cfg.URL)
	e.js, _ = jetstream.New(e.nc)

	e.nc.Subscribe(cfg.Progress, func(m *natsgo.Msg) {
		var p models.Progress
		json.Unmarshal(m.Data, &p)
		e.prog <- p
	})

	// read the reports from the result stream
	cons, err := e.js.OrderedConsumer(ctx, cfg.StreamOut, jetstream.OrderedConsumerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	cc, _ := cons.Consume(func(m jetstream.Msg) {
		var r models.Result
		json.Unmarshal(m.Data(), &r)
		e.out <- &r
	})

	done := make(chan struct{})
	go func() {
		c.Run(ctx, p, 2, time.Minute, 5*time.Second)
		close(done)
	}()

	t.Cleanup(func() {
		cc.Stop()
		cancel()
		<-done
		e.nc.Close()
	})

	return e
}

func (e *env) send(t *testing.T, body string) {
	t.Helper()
	if _, err := e.js.Publish(context.Background(), e.cfg.In, []byte(body)); err != nil {
		t.Fatal(err)
	}
}

func (e *env) next(t *testing.T) *models.Result {
	t.Helper()
	select {
	case r := <-e.out:
		return r
	case <-time.After(10 * time.Second):
		t.Fatal("no report")
	}
	return nil
}

func TestFinalAndRepublish(t *testing.T) {
	p := &scripted{fn: func(d *Delivery, n int) *models.Result { return result(d, models.StatusComplete) }}
	e := start(t, p, nil)

	e.send(t, `{"job_id":"j1","id":7,"url":"https://x/a.flac"}`)
	r := e.next(t)
	if r.JobID != "j1" || r.Status != models.StatusComplete || r.ID != 7 {
		t.Fatalf("%+v", r)
	}

	// progress is monotonic
	got := []int{}
	for len(got) < 2 {
		select {
		case pr := <-e.prog:
			got = append(got, pr.Progress)
		case <-time.After(3 * time.Second):
			t.Fatal("no progress")
		}
	}
	if got[1] < got[0] || got[0] != 50 {
		t.Fatalf("progress %v", got)
	}

	// a duplicate delivery of the same job: the stored report, no analysis
	// (the result stream drops the duplicate message id, so read the counter)
	e.send(t, `{"job_id":"j1","id":7,"url":"https://x/a.flac"}`)
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		var b strings.Builder
		e.m.WritePrometheus(&b)
		if strings.Contains(b.String(), "reporter_jobs_republished_total 1") {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if p.count("j1") != 1 {
		t.Fatalf("processed %d times", p.count("j1"))
	}
	var b strings.Builder
	e.m.WritePrometheus(&b)
	if !strings.Contains(b.String(), "reporter_jobs_republished_total 1") {
		t.Fatal("not republished")
	}
}

func TestRetryThenFinal(t *testing.T) {
	p := &scripted{fn: func(d *Delivery, n int) *models.Result {
		r := result(d, models.StatusFailed)
		r.Retryable = true
		return r
	}}
	e := start(t, p, nil)

	e.send(t, `{"job_id":"j2","url":"https://x/a.flac"}`)
	r := e.next(t)
	if r.Status != models.StatusFailed {
		t.Fatalf("%+v", r)
	}
	if p.count("j2") != 3 {
		t.Fatalf("deliveries %d, want NATS_MAX_DELIVER=3", p.count("j2"))
	}
}

func TestInvalidAndUnreadable(t *testing.T) {
	p := &scripted{fn: func(d *Delivery, n int) *models.Result { return result(d, models.StatusComplete) }}
	e := start(t, p, nil)

	e.send(t, `not json`)
	e.send(t, `{"job_id":"j3","id":"not a number"}`)

	r := e.next(t)
	if r.JobID != "j3" || r.Status != models.StatusFailed || len(r.Errors) != 1 || r.Errors[0].Code != models.CodeInvalidJob {
		t.Fatalf("%+v", r)
	}
	if p.count("j3") != 0 {
		t.Fatal("an invalid job must not be processed")
	}
}

func TestLargeReportInObjectStore(t *testing.T) {
	big := strings.Repeat("x", 4000)
	p := &scripted{fn: func(d *Delivery, n int) *models.Result {
		r := result(d, models.StatusComplete)
		r.Summary = &models.Summary{SearchText: big}
		return r
	}}
	e := start(t, p, func(c *config.NATS) { c.MaxPayload = 1500 })

	e.send(t, `{"job_id":"j4"}`)
	r := e.next(t)
	if r.Object == nil || r.Summary != nil || r.Object.Size < 4000 {
		t.Fatalf("%+v", r)
	}

	obj, _ := e.js.ObjectStore(context.Background(), e.cfg.ObjectBucket)
	data, err := obj.GetBytes(context.Background(), r.Object.Name)
	if err != nil || !strings.Contains(string(data), big) {
		t.Fatalf("object: %v", err)
	}
}

func TestBackoff(t *testing.T) {
	c := &Consumer{cfg: config.NATS{RetryDelay: 10 * time.Second, RetryMaxDelay: time.Minute}}
	for n := uint64(1); n < 10; n++ {
		d := c.backoff(n)
		if d < time.Second || d > time.Minute {
			t.Fatalf("%d: %v", n, d)
		}
	}
	if d := c.backoff(1); d < 7*time.Second || d > 13*time.Second {
		t.Fatalf("first: %v", d)
	}
}

// blocking waits for its context: a job still running at shutdown.
type blocking struct{ started chan struct{} }

func (a *blocking) Process(ctx context.Context, d *Delivery) *models.Result {
	close(a.started)
	<-ctx.Done()
	return result(d, models.StatusFailed)
}

func TestShutdownNaksUnfinished(t *testing.T) {
	cfg := config.Defaults().NATS
	cfg.URL = natstest.Server(t)
	cfg.Storage = "memory"
	cfg.AckWait = 30 * time.Second // a redelivery within the test is the nak, not the ack wait
	log := slog.New(slog.NewTextHandler(io.Discard, nil))

	// the first instance stops while the job runs
	ctx, cancel := context.WithCancel(context.Background())
	c1, err := Open(ctx, cfg, "one", false, log, nil)
	if err != nil {
		t.Fatal(err)
	}
	b := &blocking{started: make(chan struct{})}
	done := make(chan struct{})
	go func() {
		c1.Run(ctx, b, 1, time.Minute, 300*time.Millisecond)
		close(done)
	}()

	nc, _ := natsgo.Connect(cfg.URL)
	defer nc.Close()
	js, _ := jetstream.New(nc)
	js.Publish(context.Background(), cfg.In, []byte(`{"job_id":"s1"}`))

	select {
	case <-b.started:
	case <-time.After(5 * time.Second):
		t.Fatal("the job did not start")
	}
	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not stop after the shutdown timeout")
	}

	// a second instance gets the nak'ed job at once and reports it
	p := &scripted{fn: func(d *Delivery, n int) *models.Result { return result(d, models.StatusComplete) }}
	e := start(t, p, func(c *config.NATS) { c.URL = cfg.URL; c.AckWait = 30 * time.Second })
	r := e.next(t)
	if r.JobID != "s1" || r.Status != models.StatusComplete {
		t.Fatalf("%+v", r)
	}
}

func TestReconnect(t *testing.T) {
	url, restart := natstest.Restartable(t)
	p := &scripted{fn: func(d *Delivery, n int) *models.Result { return result(d, models.StatusComplete) }}
	e := start(t, p, func(c *config.NATS) { c.URL = url; c.Storage = "file" })

	e.send(t, `{"job_id":"r1"}`)
	if r := e.next(t); r.JobID != "r1" {
		t.Fatalf("%+v", r)
	}

	// the server goes away and comes back on the same port and store
	restart(time.Second)

	deadline := time.Now().Add(15 * time.Second)
	for e.nc.Status() != natsgo.CONNECTED && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
	}

	e.send(t, `{"job_id":"r2"}`)
	select {
	case r := <-e.out:
		if r.JobID != "r2" {
			t.Fatalf("%+v", r)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("no report after the reconnect")
	}
}

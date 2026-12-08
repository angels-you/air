package client_test

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/angels-you/air/client"
	"github.com/angels-you/air/internal/config"
	"github.com/angels-you/air/internal/metrics"
	airnats "github.com/angels-you/air/internal/nats"
	"github.com/angels-you/air/internal/natstest"
	"github.com/angels-you/air/models"
)

// service answers every job like AIR does, with a scripted report.
type service struct {
	mu   sync.Mutex
	jobs []*models.Job
	fn   func(j *models.Job) *models.Result
}

func (a *service) Process(ctx context.Context, d *airnats.Delivery) *models.Result {
	a.mu.Lock()
	a.jobs = append(a.jobs, d.Job)
	a.mu.Unlock()

	if d.Progress != nil {
		d.Progress(models.Progress{Stage: "analyzing", Progress: 50})
	}

	r := &models.Result{SchemaVersion: models.SchemaVersion, JobID: d.Job.JobID, ID: d.Job.ID, Status: models.StatusComplete, Warnings: []string{}, Meta: d.Job.Meta}
	if a.fn != nil {
		r = a.fn(d.Job)
	}
	return r
}

// start runs the real consumer of AIR on a fresh server and a client on it.
func start(t *testing.T, s *service, mutate func(*config.NATS)) *client.Client {
	t.Helper()

	cfg := config.Defaults().NATS
	cfg.URL = natstest.Server(t)
	cfg.Storage = "memory"
	cfg.AckWait = 3 * time.Second
	cfg.Progress = "music.report.progress"
	if mutate != nil {
		mutate(&cfg)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cons, err := airnats.Open(ctx, cfg, "test", true, slog.New(slog.NewTextHandler(io.Discard, nil)), &metrics.Metrics{})
	if err != nil {
		t.Fatal(err)
	}

	done := make(chan struct{})
	go func() {
		cons.Run(ctx, s, 2, time.Minute, 5*time.Second)
		close(done)
	}()

	// the subjects of the service: its defaults are not those of the client
	c, err := client.New(ctx, client.Config{URL: cfg.URL, In: cfg.In, Out: cfg.Out, Progress: cfg.Progress})
	if err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		c.Close()
		cancel()
		<-done
	})

	return c
}

// collect reads reports in the background until n arrived.
func collect(t *testing.T, c *client.Client, durable string, n int) func() []*models.Result {
	t.Helper()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	var mu sync.Mutex
	var got []*models.Result
	done := make(chan error, 1)

	go func() {
		done <- c.Results(ctx, durable, func(_ context.Context, r *models.Result) error {
			mu.Lock()
			defer mu.Unlock()

			got = append(got, r)
			if len(got) == n {
				cancel()
			}
			return nil
		})
	}()

	return func() []*models.Result {
		defer cancel()
		if err := <-done; err != nil {
			t.Fatal(err)
		}

		mu.Lock()
		defer mu.Unlock()
		if len(got) != n {
			t.Fatalf("reports: %d of %d", len(got), n)
		}
		return got
	}
}

func TestSendResultsProgress(t *testing.T) {
	s := &service{}
	c := start(t, s, nil)
	ctx := context.Background()

	var mu sync.Mutex
	var events []models.Progress
	stop, err := c.Progress(func(p models.Progress) {
		mu.Lock()
		events = append(events, p)
		mu.Unlock()
	})
	if err != nil {
		t.Fatal(err)
	}
	defer stop()

	wait := collect(t, c, "backend", 2)

	job := client.NewJob(12345, "https://storage.example.com/song.flac")
	job.Artist = "TFNY"
	job.Options.Profile = "technical"
	job.Options.Lyrics = false
	job.Meta = []byte(`{"k":"v"}`)
	if err := c.Send(ctx, job); err != nil {
		t.Fatal(err)
	}
	if err := c.Send(ctx, client.NewJob(777, "https://storage.example.com/b.flac")); err != nil {
		t.Fatal(err)
	}

	// the track ids come back in the reports
	ids := map[int64]*models.Result{}
	for _, r := range wait() {
		ids[r.ID] = r
	}
	r := ids[12345]
	if r == nil || ids[777] == nil || r.JobID != job.JobID || r.Status != models.StatusComplete || string(r.Meta) != `{"k":"v"}` {
		t.Fatalf("reports = %+v", ids)
	}

	// the service got the job as the client built it
	var got *models.Job
	for _, j := range s.jobs {
		if j.ID == 12345 {
			got = j
		}
	}
	if got == nil || got.Artist != "TFNY" || got.Options.Profile != "technical" || got.Options.Lyrics || !got.Options.Summary || got.Created == 0 {
		t.Fatalf("job = %+v", got)
	}

	mu.Lock()
	defer mu.Unlock()
	seen := map[int64]bool{}
	for _, p := range events {
		seen[p.ID] = p.Progress == 50
	}
	if !seen[12345] || !seen[777] {
		t.Fatalf("progress = %+v", events)
	}
}

func TestSendDuplicate(t *testing.T) {
	c := start(t, &service{}, nil)
	ctx := context.Background()

	// the progress subject has no default
	bare, err := client.New(ctx, client.Config{URL: c.URL()})
	if err != nil {
		t.Fatal(err)
	}
	defer bare.Close()
	if _, err := bare.Progress(func(models.Progress) {}); !errors.Is(err, client.ErrNoProgress) {
		t.Fatalf("progress without a subject: %v", err)
	}

	if err := c.Send(ctx, &models.Job{ID: 1}); !errors.Is(err, client.ErrNoURL) {
		t.Fatalf("no url: %v", err)
	}

	job := client.NewJob(1, "https://storage.example.com/a.flac")
	job.JobID = "fixed-1"
	if err := c.Send(ctx, job); err != nil {
		t.Fatal(err)
	}
	if err := c.Send(ctx, job); !errors.Is(err, client.ErrDuplicate) {
		t.Fatalf("duplicate: %v", err)
	}
}

func TestLargeReport(t *testing.T) {
	big := strings.Repeat("x", 4000)
	s := &service{fn: func(j *models.Job) *models.Result {
		return &models.Result{SchemaVersion: models.SchemaVersion, JobID: j.JobID, ID: j.ID, Status: models.StatusComplete,
			Warnings: []string{}, Metadata: map[string]any{"big": big}}
	}}
	c := start(t, s, func(n *config.NATS) { n.MaxPayload = 1500 })

	wait := collect(t, c, "backend", 1)
	if err := c.Send(context.Background(), client.NewJob(5, "https://storage.example.com/a.flac")); err != nil {
		t.Fatal(err)
	}

	res := wait()[0]
	if res.ID != 5 || res.Object == nil || res.Metadata["big"] != big {
		t.Fatalf("the full report was not read from the object store: object=%+v metadata=%d", res.Object, len(res.Metadata))
	}
}

func TestResultsRedelivery(t *testing.T) {
	c := start(t, &service{}, nil)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	if err := c.Send(ctx, client.NewJob(9, "https://storage.example.com/a.flac")); err != nil {
		t.Fatal(err)
	}

	// the first handling fails: the report comes again
	calls := 0
	read, stop := context.WithCancel(ctx)
	err := c.Results(read, "backend", func(_ context.Context, r *models.Result) error {
		calls++
		if calls == 1 {
			return errors.New("database is down")
		}
		stop()
		return nil
	})
	if err != nil || calls != 2 {
		t.Fatalf("calls = %d, err = %v", calls, err)
	}

	// acked: the same durable gets nothing more
	again, stop2 := context.WithTimeout(ctx, time.Second)
	defer stop2()
	c.Results(again, "backend", func(_ context.Context, r *models.Result) error {
		t.Errorf("redelivered %d", r.ID)
		return nil
	})
}

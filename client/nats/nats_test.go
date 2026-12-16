package airnats_test

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log/slog"
	"sync"
	"testing"
	"time"

	"github.com/angels-you/air/client"
	natsclient "github.com/angels-you/air/client/nats"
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

	early []string // keys of the parts published before the report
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

	// like the pipeline: these parts go out while the job runs
	for _, key := range a.early {
		d.Part(r.Message(key))
	}

	return r
}

// start runs the real consumer of AIR on a fresh server and a client on it.
func start(t *testing.T, s *service, mutate func(*config.NATS)) *natsclient.Client {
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

	// the subjects of the client are the defaults of the service
	c, err := natsclient.New(ctx, natsclient.Config{URL: cfg.URL, Progress: cfg.Progress, Durable: "backend"})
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

// collect reads the end of n jobs in the background.
func collect(t *testing.T, c *natsclient.Client, n int) func() []models.ResultComplete {
	t.Helper()

	got := make(chan models.ResultComplete, n+4)
	stop, err := c.SubscribeComplete(func(v models.ResultComplete) { got <- v })
	if err != nil {
		t.Fatal(err)
	}

	return func() []models.ResultComplete {
		defer stop()

		var out []models.ResultComplete
		for len(out) < n {
			select {
			case v := <-got:
				out = append(out, v)
			case <-time.After(15 * time.Second):
				t.Fatalf("ends of jobs: %d of %d", len(out), n)
			}
		}

		return out
	}
}

func TestSendCompleteProgress(t *testing.T) {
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

	wait := collect(t, c, 2)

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

	// the track ids come back at the end of the jobs
	ids := map[any]models.ResultComplete{}
	for _, r := range wait() {
		ids[r.ID] = r
	}
	r, ok := ids[int64(12345)]
	if _, other := ids[int64(777)]; !ok || !other || r.JobID != job.JobID || r.Status != models.StatusComplete || string(r.Meta) != `{"k":"v"}` {
		t.Fatalf("ends = %+v", ids)
	}

	// the service got the job as the client built it
	var got *models.Job
	for _, j := range s.jobs {
		if j.ID == int64(12345) {
			got = j
		}
	}
	if got == nil || got.Artist != "TFNY" || got.Options.Profile != "technical" || got.Options.Lyrics || !got.Options.Summary || got.Created == 0 {
		t.Fatalf("job = %+v", got)
	}

	mu.Lock()
	defer mu.Unlock()
	seen := map[any]bool{}
	for _, p := range events {
		seen[p.ID] = p.Progress == 50
	}
	if !seen[int64(12345)] || !seen[int64(777)] {
		t.Fatalf("progress = %+v", events)
	}
}

func TestSendDuplicate(t *testing.T) {
	c := start(t, &service{}, nil)
	ctx := context.Background()

	// the progress subject has no default
	bare, err := natsclient.New(ctx, natsclient.Config{URL: c.URL()})
	if err != nil {
		t.Fatal(err)
	}
	defer bare.Close()
	if _, err := bare.Progress(func(models.Progress) {}); !errors.Is(err, natsclient.ErrNoProgress) {
		t.Fatalf("progress without a subject: %v", err)
	}

	if err := c.Send(ctx, &models.Job{ID: 1}); !errors.Is(err, natsclient.ErrNoURL) {
		t.Fatalf("no url: %v", err)
	}

	job := client.NewJob(1, "https://storage.example.com/a.flac")
	job.JobID = "fixed-1"
	if err := c.Send(ctx, job); err != nil {
		t.Fatal(err)
	}
	if err := c.Send(ctx, job); !errors.Is(err, natsclient.ErrDuplicate) {
		t.Fatalf("duplicate: %v", err)
	}
}

// TestWaveformJob verifies that JetStream receives the original peaks without a URL.
func TestWaveformJob(t *testing.T) {
	s := &service{}
	c := start(t, s, nil)
	wait := collect(t, c, 1)
	job := client.NewStructureJob("track", 90.5, []byte{0, 127, 255})
	if err := c.Send(t.Context(), job); err != nil {
		t.Fatal(err)
	}
	if got := wait()[0]; got.JobID != job.JobID {
		t.Fatal(got.JobID)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.jobs) != 1 || !s.jobs[0].WaveformOnly() || *s.jobs[0].Technical.Duration != 90.5 || !bytes.Equal(s.jobs[0].Waveform, job.Waveform) {
		t.Fatalf("jobs: %+v", s.jobs)
	}
}

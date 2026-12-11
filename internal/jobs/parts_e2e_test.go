package jobs

import (
	"context"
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

// TestPartsThroughNATS is the whole way: the client sends a job with a
// track id and forgets it, the real pipeline runs behind the real
// consumer, and the subscriptions of the client get every part with that
// id, the file first and the end last.
func TestPartsThroughNATS(t *testing.T) {
	tone := sine(t, "6")
	src := files(t, map[string]string{"a.flac": tone})
	oa := mockOpenAI(t, validSummary())
	p, temp := setup(t, oa.srv.URL)

	cfg := config.Defaults().NATS
	cfg.URL = natstest.Server(t)
	cfg.Storage = "memory"
	cfg.AckWait = 5 * time.Second

	ctx, cancel := context.WithCancel(context.Background())
	cons, err := airnats.Open(ctx, cfg, "test", false, slog.New(slog.NewTextHandler(io.Discard, nil)), &metrics.Metrics{})
	if err != nil {
		t.Fatal(err)
	}

	stopped := make(chan struct{})
	go func() {
		cons.Run(ctx, p, 1, time.Minute, 5*time.Second)
		close(stopped)
	}()

	c, err := natsclient.New(ctx, natsclient.Config{URL: cfg.URL, Durable: "backend"})
	if err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		c.Close()
		cancel()
		<-stopped
	})

	// every subscription writes the order of arrival
	var mu sync.Mutex
	var order []string
	heads := map[string]models.PartHead{}
	done := make(chan models.ResultComplete, 1)

	got := func(key string, h models.PartHead) {
		mu.Lock()
		defer mu.Unlock()
		order = append(order, key)
		heads[key] = h
	}
	sub := func(stop func(), err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(stop)
	}

	var base models.ResultBase
	var sum models.ResultSum

	sub(c.SubscribeBase(func(v models.ResultBase) { base = v; got("base", v.PartHead) }))
	sub(c.SubscribeFingerprint(func(v models.ResultFingerprint) { got("fingerprint", v.PartHead) }))
	sub(c.SubscribeTone(func(v models.ResultTone) { got("tone", v.PartHead) }))
	sub(c.SubscribeStruct(func(v models.ResultStruct) { got("struct", v.PartHead) }))
	sub(c.SubscribeLyrics(func(v models.ResultLyrics) { got("lyrics", v.PartHead) }))
	sub(c.SubscribeGenres(func(v models.ResultGenres) { got("genres", v.PartHead) }))
	sub(c.SubscribeMood(func(v models.ResultMood) { got("mood", v.PartHead) }))
	sub(c.SubscribeSum(func(v models.ResultSum) { sum = v; got("sum", v.PartHead) }))
	sub(c.SubscribeSimilar(func(v models.ResultSimilar) { got("similar", v.PartHead) }))
	sub(c.SubscribeVectors(func(v models.ResultVectors) { got("vectors", v.PartHead) }))
	sub(c.SubscribeComplete(func(v models.ResultComplete) { got("complete", v.PartHead); done <- v }))

	job := client.NewJob("track-77", src.URL+"/a.flac")
	job.Options.Profile = "standard"
	job.Options.Exclude = []string{"chromaprint"}
	if err := c.Send(ctx, job); err != nil {
		t.Fatal(err)
	}

	var end models.ResultComplete
	select {
	case end = <-done:
	case <-time.After(60 * time.Second):
		mu.Lock()
		defer mu.Unlock()
		t.Fatalf("the job did not end; parts so far: %v", order)
	}

	// the other subscriptions may still be handling their last message
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		n := len(order)
		mu.Unlock()
		if n >= 11 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}

	mu.Lock()
	defer mu.Unlock()

	if len(order) != 11 || len(heads) != 11 {
		t.Fatalf("parts = %v", order)
	}
	for key, h := range heads {
		if h.ID != "track-77" || h.JobID != job.JobID {
			t.Fatalf("%s = %+v", key, h)
		}
	}

	if end.Status != models.StatusComplete || end.Parts["base"].Status != models.StatusComplete || end.Parts["tone"].Status != models.StatusSkipped || end.Parts["sum"].Status != models.StatusComplete || end.Cost.Total <= 0 {
		t.Fatalf("complete = %+v parts = %+v", end.PartHead, end.Parts)
	}
	if base.Technical == nil || base.Technical.Format != "flac" || sum.Summary == nil || sum.Summary.SearchText != "sine tone" {
		t.Fatalf("base = %+v sum = %+v", base.Technical, sum.Summary)
	}

	// the file was out before the summary was even asked for
	if heads["base"].ElapsedMS > heads["sum"].ElapsedMS || heads["sum"].ElapsedMS > end.ElapsedMS {
		t.Fatalf("elapsed: base %d, sum %d, complete %d", heads["base"].ElapsedMS, heads["sum"].ElapsedMS, end.ElapsedMS)
	}

	noJobFolders(t, temp)
}

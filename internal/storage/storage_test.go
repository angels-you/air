package storage

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/nats-io/nats.go"
	"github.com/nats-io/nats.go/jetstream"

	"github.com/angels-you/air/internal/natstest"
	"github.com/angels-you/air/models"
)

func open(t *testing.T) *Store {
	t.Helper()
	nc, err := nats.Connect(natstest.Server(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(nc.Close)

	js, _ := jetstream.New(nc)
	s, err := Open(context.Background(), js, Config{KVBucket: "jobs", ObjectBucket: "results", Storage: "memory", Replicas: 1, Setup: true, KVTTL: time.Hour, ObjectTTL: time.Hour})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestLock(t *testing.T) {
	s := open(t)
	ctx := context.Background()

	l, err := s.Lock(ctx, "job/1 with spaces", "a", time.Minute)
	if err != nil {
		t.Fatal(err)
	}

	if _, err := s.Lock(ctx, "job/1 with spaces", "b", time.Minute); !errors.Is(err, ErrLocked) {
		t.Fatalf("second instance: %v", err)
	}

	if err := l.Refresh(ctx, time.Minute); err != nil {
		t.Fatal(err)
	}
	if err := l.Release(ctx); err != nil {
		t.Fatal(err)
	}

	// a stale lease (crashed instance) is taken over
	if _, err := s.Lock(ctx, "job2", "a", -time.Second); err != nil {
		t.Fatal(err)
	}
	l2, err := s.Lock(ctx, "job2", "b", time.Minute)
	if err != nil {
		t.Fatalf("takeover: %v", err)
	}
	if _, err := s.Lock(ctx, "job2", "c", time.Minute); !errors.Is(err, ErrLocked) {
		t.Fatal(err)
	}
	_ = l2
}

func TestConcurrentLock(t *testing.T) {
	s := open(t)
	won := make(chan bool, 10)
	for i := range 10 {
		go func() {
			_, err := s.Lock(context.Background(), "race", string(rune('a'+i)), time.Minute)
			won <- err == nil
		}()
	}
	n := 0
	for range 10 {
		if <-won {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("%d instances hold the lock", n)
	}
}

func TestResults(t *testing.T) {
	s := open(t)
	ctx := context.Background()

	r := &models.ProviderResult{Provider: "gemini", Status: models.StatusComplete}
	r.Ensure().Description = "dreamy"
	if err := s.SaveResult(ctx, "j", "gemini", "sha1", r); err != nil {
		t.Fatal(err)
	}

	got, err := s.LoadResult(ctx, "j", "gemini", "sha1")
	if err != nil || got.Out == nil || got.Out.Description != "dreamy" {
		t.Fatalf("%v %+v", err, got)
	}

	if _, err := s.LoadResult(ctx, "j", "gemini", "other-file"); !errors.Is(err, ErrNotFound) {
		t.Fatal("a result of another file must not be reused")
	}

	s.SaveAsync(ctx, "j", "cyanite", "ext-1")
	if id, _ := s.LoadAsync(ctx, "j", "cyanite"); id != "ext-1" {
		t.Fatal(id)
	}
	s.ClearAsync(ctx, "j", "cyanite")
	if _, err := s.LoadAsync(ctx, "j", "cyanite"); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}

	ref, err := s.SaveReport(ctx, "j", []byte(`{"job_id":"j"}`))
	if err != nil || ref.Size != 14 || len(ref.SHA256) != 64 {
		t.Fatal(err, ref)
	}
	if data, _ := s.LoadReport(ctx, "j"); string(data) != `{"job_id":"j"}` {
		t.Fatal(string(data))
	}
}

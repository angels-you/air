package runpod

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"
)

// TestQueue checks cancellation, single admission and a shared cold-start delay.
func TestQueue(t *testing.T) {
	synctest.Test(t, checkQueue)
}

// checkQueue exercises both waiting states without a live GPU.
func checkQueue(t *testing.T) {
	q := NewQueue(3 * time.Second)
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	if err := q.Enter(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	start := time.Now()
	if err := q.Enter(t.Context()); err != nil || time.Since(start) != 3*time.Second {
		t.Fatal("missing wait", err)
	}
	next, stop := context.WithTimeout(t.Context(), time.Second)
	defer stop()
	if err := q.Enter(next); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal("second upload admitted", err)
	}
	q.Leave()
	start = time.Now()
	if err := q.Enter(t.Context()); err != nil || !time.Now().Equal(start) {
		t.Fatal("warm queue delayed", err)
	}
	q.Leave()
}

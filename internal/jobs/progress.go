package jobs

import (
	"sync"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// progress turns the stages into approximate, monotonic events.
type progress struct {
	fn func(models.Progress)

	mu                  sync.Mutex
	last                int
	total, done, failed int
}

// newProgress wraps the publisher of the delivery; nil sends nothing.
func newProgress(fn func(models.Progress)) *progress {
	return &progress{fn: fn}
}

// send publishes stage at percent (never lower than the last).
func (a *progress) send(stage string, percent int, counts *[3]int) {
	if a == nil || a.fn == nil {
		return
	}

	// under the lock: concurrent providers must not reorder the events
	a.mu.Lock()
	defer a.mu.Unlock()

	if counts != nil {
		a.total, a.done, a.failed = counts[0], counts[1], counts[2]
	}
	percent = max(percent, a.last)
	a.last = percent
	a.fn(models.Progress{Stage: stage, Progress: percent, ProvidersTotal: a.total, ProvidersComplete: a.done, ProvidersFailed: a.failed})
}

// runner maps the runner callbacks: analyzers 10..80, summary 85, embeddings 92.
func (a *progress) runner() providers.Progress {
	return func(stage providers.Stage, done, failed, total int) {
		counts := &[3]int{total, done, failed}

		switch stage {
		case providers.StageAnalyze:
			pct := 10
			if total > 0 {
				pct += 70 * (done + failed) / total
			}
			a.send("analyzing", pct, counts)
		case providers.StageAggregate:
			a.send("aggregating", 85, counts)
		case providers.StageEmbed:
			a.send("embedding", 92, counts)
		}
	}
}

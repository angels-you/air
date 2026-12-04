package web

import (
	"context"
	"sort"
	"sync"
	"time"

	"github.com/angels-you/air/models"
)

// check is one uploaded track and its job.
type check struct {
	mu sync.Mutex

	id      string
	name    string // the file name for the page, never a path
	profile string // asked; empty: the default
	size    int64
	sha256  string
	created time.Time

	stage    string // queued, then the job stages, finished or cancelled
	percent  int
	total    int
	done     int
	failed   int
	result   *models.Result
	summary  *Summary
	cached   bool // the report of an earlier check of the same file
	canceled bool // a person stopped it

	cancel context.CancelFunc
}

// view is a check as the page reads it.
type view struct {
	ID       string         `json:"id"`
	Name     string         `json:"name"`
	Profile  string         `json:"profile"`
	Size     int64          `json:"size"`
	SHA256   string         `json:"sha256,omitempty"`
	Created  int64          `json:"created"`
	Stage    string         `json:"stage"`
	Progress int            `json:"progress"` // 0..100
	Total    int            `json:"providers_total"`
	Done     int            `json:"providers_complete"`
	Failed   int            `json:"providers_failed"`
	Finished bool           `json:"finished"`
	Cached   bool           `json:"cached"`
	Summary  *Summary       `json:"summary,omitempty"`
	Result   *models.Result `json:"result,omitempty"`
}

// view of the check; full adds the report.
func (a *check) view(full bool) view {
	a.mu.Lock()
	defer a.mu.Unlock()

	v := view{
		ID:       a.id,
		Name:     a.name,
		Profile:  a.profile,
		Size:     a.size,
		SHA256:   a.sha256,
		Created:  a.created.Unix(),
		Stage:    a.stage,
		Progress: a.percent,
		Total:    a.total,
		Done:     a.done,
		Failed:   a.failed,
		Finished: a.result != nil,
		Cached:   a.cached,
		Summary:  a.summary,
	}

	if full {
		v.Result = a.result
	}

	return v
}

// progress records a job event (the pipeline calls it).
func (a *check) progress(p models.Progress) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.result != nil || a.canceled {
		return
	}

	a.stage = p.Stage
	a.percent = max(a.percent, p.Progress)
	a.total, a.done, a.failed = p.ProvidersTotal, p.ProvidersComplete, p.ProvidersFailed
}

// stop cancels a running check.
func (a *check) stop() {
	a.mu.Lock()
	stop := a.cancel
	if a.result == nil {
		a.canceled = true
		a.stage = "cancelling"
	}
	a.mu.Unlock()

	if stop != nil {
		stop()
	}
}

// stopped reports whether a person cancelled the check.
func (a *check) stopped() bool {
	a.mu.Lock()
	defer a.mu.Unlock()

	return a.canceled
}

// finish stores the report; cancelled marks a check a person stopped.
func (a *check) finish(res *models.Result, cancelled bool) {
	if cancelled && res.Status != models.StatusCancelled {
		res.Status = models.StatusCancelled
	}

	s := Summarize(res)

	a.mu.Lock()
	defer a.mu.Unlock()

	a.result = res
	a.summary = &s
	a.percent = 100
	a.stage = "finished"
	if res.Status == models.StatusCancelled {
		a.stage = "cancelled"
	}
}

// finished reports whether the job ended.
func (a *check) finished() bool {
	a.mu.Lock()
	defer a.mu.Unlock()

	return a.result != nil
}

// reusable: a finished report worth giving to the same file again.
func (a *check) reusable(profile string) *models.Result {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.result == nil || a.profile != profile {
		return nil
	}

	switch a.result.Status {
	case models.StatusComplete, models.StatusPartial:
		return a.result
	}

	return nil
}

// store keeps the checks of the last hour in memory: no database, a
// restart forgets them.
type store struct {
	mu     sync.Mutex
	checks map[string]*check
	ttl    time.Duration
	max    int
}

// newStore keeps max checks for ttl.
func newStore(ttl time.Duration, max int) *store {
	return &store{checks: map[string]*check{}, ttl: ttl, max: max}
}

// add stores a check and drops the old ones.
func (a *store) add(c *check) {
	a.mu.Lock()
	defer a.mu.Unlock()

	a.checks[c.id] = c
	a.prune()
}

// get is a check by id.
func (a *store) get(id string) *check {
	a.mu.Lock()
	defer a.mu.Unlock()

	return a.checks[id]
}

// same is the newest reusable report of a file with this sha256 and profile.
func (a *store) same(sha, profile string) *models.Result {
	for _, c := range a.list() {
		if c.sha256 != sha {
			continue
		}

		res := c.reusable(profile)
		if res != nil {
			return res
		}
	}

	return nil
}

// list is every check, newest first.
func (a *store) list() []*check {
	a.mu.Lock()
	defer a.mu.Unlock()

	a.prune()

	out := make([]*check, 0, len(a.checks))
	for _, c := range a.checks {
		out = append(out, c)
	}

	sort.Slice(out, func(i, j int) bool { return out[i].created.After(out[j].created) })
	return out
}

// prune drops expired checks, then the oldest finished beyond max
// (running checks stay). Called with the lock held.
func (a *store) prune() {
	for id, c := range a.checks {
		if time.Since(c.created) > a.ttl && c.finished() {
			delete(a.checks, id)
		}
	}

	for len(a.checks) > a.max {
		var oldest *check
		for _, c := range a.checks {
			if c.finished() && (oldest == nil || c.created.Before(oldest.created)) {
				oldest = c
			}
		}

		if oldest == nil {
			return
		}
		delete(a.checks, oldest.id)
	}
}

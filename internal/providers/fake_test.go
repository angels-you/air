package providers

import (
	"context"
	"sync"
	"sync/atomic"
	"time"

	"github.com/angels-you/air/models"
)

// fake is a provider whose behaviour the test sets.
type fake struct {
	name     string
	off      bool
	caps     []models.Capability
	info     Info
	checkErr error
	analyze  func(ctx context.Context, req *Request) (*models.ProviderResult, error)
	calls    atomic.Int32
}

func (a *fake) Name() string    { return a.name }
func (a *fake) Version() string { return "test" }
func (a *fake) Enabled() bool   { return !a.off }
func (a *fake) Capabilities() []models.Capability {
	if a.caps == nil {
		return []models.Capability{models.CapabilityGenre}
	}
	return a.caps
}
func (a *fake) Info() Info   { return a.info }
func (a *fake) Check() error { return a.checkErr }
func (a *fake) Analyze(ctx context.Context, req *Request) (*models.ProviderResult, error) {
	a.calls.Add(1)
	if a.analyze != nil {
		return a.analyze(ctx, req)
	}
	r := NewResult(a, models.StatusComplete)
	return r, nil
}

// priced is a fake with an Estimator.
type priced struct {
	*fake
	model string
	usage *models.Usage
}

func (a *priced) Estimate(req *Request) (string, *models.Usage) { return a.model, a.usage }

// asyncFake is a submit/poll/cancel provider.
type asyncFake struct {
	*fake
	doneAfter int // polls until done, 0: never
	submits   atomic.Int32
	polls     atomic.Int32
	cancels   atomic.Int32

	mu       sync.Mutex
	polledID []string
	canceled []string
}

func (a *asyncFake) Submit(ctx context.Context, req *Request) (string, error) {
	a.submits.Add(1)
	return "ext-new", nil
}

func (a *asyncFake) Poll(ctx context.Context, req *Request, id string) (*models.ProviderResult, bool, error) {
	n := a.polls.Add(1)
	a.mu.Lock()
	a.polledID = append(a.polledID, id)
	a.mu.Unlock()

	if a.doneAfter > 0 && int(n) >= a.doneAfter {
		r := NewResult(a, models.StatusComplete)
		r.Data = map[string]any{"external_id": id}
		return r, true, nil
	}
	return nil, false, nil
}

func (a *asyncFake) Cancel(ctx context.Context, id string) error {
	a.cancels.Add(1)
	a.mu.Lock()
	a.canceled = append(a.canceled, id)
	a.mu.Unlock()
	return nil
}

func (a *asyncFake) PollInterval() time.Duration { return 10 * time.Millisecond }

// memStore is an in-memory Store.
type memStore struct {
	mu      sync.Mutex
	results map[string]*models.ProviderResult
	async   map[string]string
	saved   []string
	cleared []string
}

func newStore() *memStore {
	return &memStore{results: map[string]*models.ProviderResult{}, async: map[string]string{}}
}

func (a *memStore) LoadResult(ctx context.Context, jobID, provider, sha string) (*models.ProviderResult, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.results[jobID+"/"+provider+"/"+sha], nil
}

func (a *memStore) SaveResult(ctx context.Context, jobID, provider, sha string, r *models.ProviderResult) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.results[jobID+"/"+provider+"/"+sha] = r
	a.saved = append(a.saved, provider)
	return nil
}

func (a *memStore) LoadAsync(ctx context.Context, jobID, provider string) (string, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.async[jobID+"/"+provider], nil
}

func (a *memStore) SaveAsync(ctx context.Context, jobID, provider, id string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.async[jobID+"/"+provider] = id
	return nil
}

func (a *memStore) ClearAsync(ctx context.Context, jobID, provider string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	delete(a.async, jobID+"/"+provider)
	a.cleared = append(a.cleared, provider)
	return nil
}

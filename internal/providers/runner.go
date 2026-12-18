package providers

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"slices"
	"sync"
	"time"

	"github.com/angels-you/air/internal/pricing"
	"github.com/angels-you/air/models"
)

// Store keeps provider state across deliveries of a job (NATS KV): the
// results of paid providers, reused instead of paying again, and the
// external ids of async analyses.
type Store interface {
	LoadResult(ctx context.Context, jobID, provider, sha256 string) (*models.ProviderResult, error)
	SaveResult(ctx context.Context, jobID, provider, sha256 string, r *models.ProviderResult) error
	LoadAsync(ctx context.Context, jobID, provider string) (string, error)
	SaveAsync(ctx context.Context, jobID, provider, externalID string) error
	ClearAsync(ctx context.Context, jobID, provider string) error
}

// Observer receives every finished provider (metrics).
type Observer interface {
	ProviderFinished(r *models.ProviderResult, elapsed time.Duration)
	BudgetExceeded(provider string)
}

// Runner executes the plan of a job. CPU and GPU limits are shared by
// every job of the instance; ProviderConcurrency bounds one job.
type Runner struct {
	Pricing             *pricing.Table
	StrictBudget        bool // unknown price: the provider does not run
	ProviderConcurrency int
	Store               Store    // nil: no reuse across deliveries
	Observer            Observer // nil: none
	Log                 *slog.Logger

	// Grace is how long a provider that ignores its context is waited
	// for after its deadline before it is reported as timed out
	Grace time.Duration

	// DefaultTimeout bounds a network provider without its own timeout
	// (HTTP_TIMEOUT); the stage deadline bounds everything anyway
	DefaultTimeout time.Duration

	cpu, gpu chan struct{}
	once     sync.Once
	CPU      int
	GPU      int
}

// Progress is called when a provider ends.
type Progress func(stage Stage, done, failed, total int)

// Deadlines of the stages.
type Deadlines struct {
	Analyze   time.Time // analyzers still running then are cut (timeout)
	Aggregate time.Time
	Embed     time.Time
}

// Run executes every planned provider stage by stage and returns their
// results, the refusals of the plan included. It never fails: every
// planned provider ends with a result.
func (a *Runner) Run(ctx context.Context, req *Request, plan *Plan, budget *pricing.Budget, dl Deadlines, progress Progress) *Results {
	a.once.Do(a.init)

	results := req.Results
	if results == nil {
		results = NewResults()
		req.Results = results
	}

	for _, r := range plan.Refused {
		results.Put(r)
	}

	// The duration is authoritative only after probing. Skip before
	// reservations, health checks, file preparation or remote uploads.
	if req.Duration() > 600 && plan.Has(models.StructureMath) {
		for _, p := range plan.Run {
			if slices.Contains(StructureLocal, p.Provider.Name()) {
				results.Put(Skip(p.Provider, models.StatusSkipped, models.CodeTooLong, "structure uses the waveform above 600 seconds"))
			}
		}
	}

	// the summary budget is reserved first: it is the report
	held := a.holdSummary(req, plan, budget, results)

	// the refusals are results too: the parts made of them are known now
	req.changed()

	stages := map[Stage][]*Planned{}
	total := 0
	for _, p := range plan.Run {
		if results.Get(p.Provider.Name()) != nil {
			continue
		}

		stages[p.Info.Stage] = append(stages[p.Info.Stage], p)
		total++
	}

	counter := &counter{total: total, progress: progress}

	for _, stage := range []Stage{StageAnalyze, StageAggregate, StageEmbed} {
		list := stages[stage]
		if len(list) == 0 {
			continue
		}

		sctx, cancel := a.stageContext(ctx, stage, dl)
		a.stage(sctx, req, stage, list, budget, held, counter)
		cancel()
	}

	return results
}

// stageContext bounds a stage by its deadline.
func (a *Runner) stageContext(ctx context.Context, stage Stage, dl Deadlines) (context.Context, context.CancelFunc) {
	var at time.Time
	switch stage {
	case StageAnalyze:
		at = dl.Analyze
	case StageAggregate:
		at = dl.Aggregate
	case StageEmbed:
		at = dl.Embed
	}

	if at.IsZero() {
		return context.WithCancel(ctx)
	}

	return context.WithDeadline(ctx, at)
}

// counter counts finished providers for the progress events.
type counter struct {
	mu       sync.Mutex
	done     int
	failed   int
	total    int
	progress Progress
}

// add counts one result.
func (a *counter) add(stage Stage, r *models.ProviderResult) {
	a.mu.Lock()
	a.done++
	if r.Status == models.StatusFailed || r.Status == models.StatusTimeout {
		a.failed++
	}
	done, failed, total := a.done, a.failed, a.total
	a.mu.Unlock()

	if a.progress != nil {
		a.progress(stage, done, failed, total)
	}
}

// stage runs the providers of one stage: each waits for its planned soft
// dependencies, then for a slot.
func (a *Runner) stage(ctx context.Context, req *Request, stage Stage, list []*Planned, budget *pricing.Budget, held map[string]bool, c *counter) {
	done := map[string]chan struct{}{}
	for _, p := range list {
		done[p.Provider.Name()] = make(chan struct{})
	}

	slots := make(chan struct{}, max(a.ProviderConcurrency, 1))

	var wg sync.WaitGroup
	for _, p := range list {
		wg.Add(1)
		go func() {
			defer wg.Done()

			name := p.Provider.Name()
			defer close(done[name])

			// the dependencies of this stage that are planned, and the
			// first planned one of the alternatives
			deps := p.Info.After
			for _, dep := range p.Info.AfterAny {
				if _, ok := done[dep]; ok && dep != name {
					deps = append(append([]string(nil), deps...), dep)
					break
				}
			}

			for _, dep := range deps {
				ch, ok := done[dep]
				if !ok || dep == name {
					continue
				}

				select {
				case <-ch:
				case <-ctx.Done():
				}
			}

			r := a.one(ctx, req, p, slots, budget, held[name])
			req.Results.Put(r)
			req.changed()
			c.add(stage, r)
		}()
	}
	wg.Wait()
}

// one runs a provider and returns its finished result.
func (a *Runner) one(ctx context.Context, req *Request, p *Planned, slots chan struct{}, budget *pricing.Budget, held bool) *models.ProviderResult {
	name := p.Provider.Name()
	log := req.Log
	if log == nil {
		log = a.Log
	}

	// Decide before looking up paid results or reserving budget. Dependencies
	// ensure that higher-priority results are final at this point.
	if (name == models.StructureGPT || name == models.StructureMath) && len(req.Results.Sections()) > 0 {
		r := Skip(p.Provider, models.StatusSkipped, models.CodeNotRequested, "preferred structure already available")
		return a.finish(req, p, r, time.Now(), log)
	}

	// a slot of the job, then of the device
	select {
	case slots <- struct{}{}:
	case <-ctx.Done():
		return a.finish(req, p, a.ended(p.Provider, ctx), time.Now(), log)
	}
	defer func() { <-slots }()

	release, err := a.device(ctx, p.Info.Device)
	if err != nil {
		return a.finish(req, p, a.ended(p.Provider, ctx), time.Now(), log)
	}
	defer release()

	started := time.Now()

	// a result paid in an earlier delivery
	if reused := a.reuse(ctx, req, p); reused != nil {
		if held {
			budget.Release(name)
		}
		if reused.Cost != nil {
			budget.Settle(name, reused.Cost.Amount)
		}

		return a.finish(req, p, reused, started, log)
	}

	// the budget: the estimate reserved before any request
	reserved, refusal := a.reserve(req, p, budget, held)
	if refusal != nil {
		return a.finish(req, p, refusal, started, log)
	}

	// the provider timeout, else HTTP_TIMEOUT for a network provider
	timeout := p.Info.Timeout
	if timeout <= 0 && p.Info.Kind != models.KindLocal {
		timeout = a.DefaultTimeout
	}

	// A slow model must leave time for the fallback before the stage ends.
	if end, ok := ctx.Deadline(); ok && (name == models.SongFormer || name == models.StructureGPT) {
		left := time.Until(end)
		reserve := min(left/10, 5*time.Second)
		if name == models.SongFormer {
			reserve = min(left/3, 2*time.Minute)
		}
		if timeout <= 0 || timeout > left-reserve {
			timeout = max(time.Nanosecond, left-reserve)
		}
	}

	pctx := ctx
	if timeout > 0 {
		var cancel context.CancelFunc
		pctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}

	r := a.call(pctx, req, p)

	// the cost of the real usage, the estimate when there is none
	a.price(p, r, reserved)
	if r.Cost != nil {
		budget.Settle(name, r.Cost.Amount)
	} else {
		budget.Release(name)
	}

	// a paid result is kept for a redelivery of the job
	if a.Store != nil && !p.Info.Free && r.Status.Useful() {
		serr := a.Store.SaveResult(context.WithoutCancel(ctx), req.Job.JobID, name, req.SHA256, r)
		if serr != nil {
			log.Warn("provider result not stored", "provider", name, "error", serr.Error())
		}
	}

	return a.finish(req, p, r, started, log)
}

// call runs Analyze (or the async flow) and survives a panic or a
// provider that ignores its context.
func (a *Runner) call(ctx context.Context, req *Request, p *Planned) *models.ProviderResult {
	out := make(chan *models.ProviderResult, 1)

	go func() {
		var r *models.ProviderResult
		defer func() {
			if v := recover(); v != nil {
				r = Fail(p.Provider, models.NewError(models.CodeInternal, "the provider adapter crashed", false, fmt.Errorf("panic: %v", v)))
			}
			out <- r
		}()

		if as, ok := p.Provider.(Async); ok {
			r = a.async(ctx, req, p.Provider, as)
		} else {
			r = a.analyze(ctx, req, p.Provider)
		}
	}()

	select {
	case r := <-out:
		return r
	case <-ctx.Done():
	}

	// the adapter gets a grace period to return its own timeout result
	grace := a.Grace
	if grace <= 0 {
		grace = 5 * time.Second
	}

	t := time.NewTimer(grace)
	defer t.Stop()

	select {
	case r := <-out:
		return r
	case <-t.C:
		return a.ended(p.Provider, ctx)
	}
}

// analyze calls a synchronous provider.
func (a *Runner) analyze(ctx context.Context, req *Request, p Provider) *models.ProviderResult {
	r, err := p.Analyze(ctx, req)
	return a.normalize(ctx, p, r, err)
}

// async submits once (the external id survives a redelivery) and polls
// until done or the deadline. A timed out analysis is cancelled so it
// stops costing.
func (a *Runner) async(ctx context.Context, req *Request, p Provider, as Async) *models.ProviderResult {
	name := p.Name()

	id := ""
	if a.Store != nil {
		id, _ = a.Store.LoadAsync(ctx, req.Job.JobID, name)
	}

	if id == "" {
		var err error
		id, err = as.Submit(ctx, req)
		if err != nil {
			return a.normalize(ctx, p, nil, err)
		}

		if a.Store != nil {
			serr := a.Store.SaveAsync(context.WithoutCancel(ctx), req.Job.JobID, name, id)
			if serr != nil && req.Log != nil {
				req.Log.Warn("async id not stored", "provider", name, "error", serr.Error())
			}
		}
	}

	interval := as.PollInterval()
	if interval <= 0 {
		interval = 5 * time.Second
	}

	for {
		r, done, err := as.Poll(ctx, req, id)
		if err != nil || done {
			if a.Store != nil {
				a.Store.ClearAsync(context.WithoutCancel(ctx), req.Job.JobID, name)
			}

			return a.normalize(ctx, p, r, err)
		}

		t := time.NewTimer(interval)
		select {
		case <-t.C:
		case <-ctx.Done():
			t.Stop()

			cctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
			as.Cancel(cctx, id)
			cancel()

			if a.Store != nil {
				a.Store.ClearAsync(context.WithoutCancel(ctx), req.Job.JobID, name)
			}

			return a.ended(p, ctx)
		}
	}
}

// normalize turns an adapter answer into a result with a status.
func (a *Runner) normalize(ctx context.Context, p Provider, r *models.ProviderResult, err error) *models.ProviderResult {
	switch {
	case err != nil && ctx.Err() != nil:
		return a.ended(p, ctx)
	case err != nil:
		return Fail(p, err)
	case r == nil:
		return Fail(p, models.NewError(models.CodeInternal, "the provider returned nothing", false, nil))
	}

	if r.Status == "" {
		r.Status = models.StatusComplete
	}

	return r
}

// ended is the result of a provider cut by its context.
func (a *Runner) ended(p Provider, ctx context.Context) *models.ProviderResult {
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		r := NewResult(p, models.StatusTimeout)
		r.Error = models.NewError(models.CodeTimeout, "provider timeout", true, nil)
		return r
	}

	r := NewResult(p, models.StatusFailed)
	r.Error = models.NewError(models.CodeCancelled, "cancelled", true, nil)
	return r
}

// reuse is the stored result of a paid provider for the same file.
func (a *Runner) reuse(ctx context.Context, req *Request, p *Planned) *models.ProviderResult {
	if a.Store == nil || p.Info.Free {
		return nil
	}

	r, err := a.Store.LoadResult(ctx, req.Job.JobID, p.Provider.Name(), req.SHA256)
	if err != nil || r == nil || !r.Status.Useful() {
		return nil
	}

	r.Reused = true
	return r
}

// holdSummary reserves the summary estimate before any analyzer: the
// summary is the report. A summary without a known price in strict mode,
// or that does not fit, is refused now.
func (a *Runner) holdSummary(req *Request, plan *Plan, budget *pricing.Budget, results *Results) map[string]bool {
	held := map[string]bool{}

	for _, p := range plan.Run {
		if !p.Info.Required || p.Info.Free {
			continue
		}

		name := p.Provider.Name()
		cost, known := a.estimate(req, p)

		var r *models.ProviderResult
		switch {
		case !known && a.StrictBudget:
			r = a.refuse(p, models.CodePriceUnknown, "no price in config/pricing.json (REPORT_STRICT_BUDGET)")
		case !budget.Reserve(name, cost):
			r = a.refuse(p, models.CodeBudgetExceeded, fmt.Sprintf("the estimate %.6f USD exceeds the budget", cost))
			a.exceeded(name)
		default:
			held[name] = true
			continue
		}

		// refused before the stages: counted by the metrics too
		results.Put(r)
		if a.Observer != nil {
			a.Observer.ProviderFinished(r, 0)
		}
	}

	return held
}

// reserve takes the estimate from the budget; a refusal when the price
// is unknown in strict mode or it does not fit.
func (a *Runner) reserve(req *Request, p *Planned, budget *pricing.Budget, held bool) (float64, *models.ProviderResult) {
	name := p.Provider.Name()
	cost, known := a.estimate(req, p)

	if held {
		return cost, nil
	}

	if p.Info.Free {
		return 0, nil
	}

	if !known && a.StrictBudget {
		return 0, a.refuse(p, models.CodePriceUnknown, "no price in config/pricing.json (REPORT_STRICT_BUDGET)")
	}

	if !budget.Reserve(name, cost) {
		a.exceeded(name)
		return 0, a.refuse(p, models.CodeBudgetExceeded, fmt.Sprintf("the estimate %.6f USD exceeds the available budget", cost))
	}

	return cost, nil
}

// estimate is the expected cost of one call and whether it is known.
func (a *Runner) estimate(req *Request, p *Planned) (float64, bool) {
	if p.Info.Free {
		return 0, true
	}

	e, ok := p.Provider.(Estimator)
	if !ok {
		return 0, false
	}

	model, usage := e.Estimate(req)
	cost, _, err := a.Pricing.Cost(p.Provider.Name(), model, usage)
	if err != nil {
		return 0, false
	}

	return cost, true
}

// price sets the cost of a finished call from its usage; the
// reservation when the usage cannot be priced but the call was made.
func (a *Runner) price(p *Planned, r *models.ProviderResult, reserved float64) {
	if r.Cost != nil {
		return
	}

	if p.Info.Free {
		r.Cost = &models.Cost{Currency: "USD", Estimated: true, Amount: 0, Basis: "local"}
		return
	}

	// nothing was sent: no cost
	if r.Usage == nil && !r.Status.Useful() {
		return
	}

	cost, id, err := a.Pricing.Cost(p.Provider.Name(), r.Model, r.Usage)
	if err == nil {
		r.Cost = &models.Cost{Currency: "USD", Estimated: true, Amount: cost, Basis: "usage", PriceID: id}
		if reserved > 0 {
			r.Cost.Reserved = &reserved
		}
		return
	}

	if reserved > 0 {
		r.Cost = &models.Cost{Currency: "USD", Estimated: true, Amount: reserved, Reserved: &reserved, Basis: "estimate"}
		return
	}

	r.Warn("cost unknown: %s", err.Error())
}

// refuse is a skipped result of a budget decision.
func (a *Runner) refuse(p *Planned, code, message string) *models.ProviderResult {
	return Skip(p.Provider, models.StatusSkipped, code, message)
}

// exceeded counts a budget refusal.
func (a *Runner) exceeded(name string) {
	if a.Observer != nil {
		a.Observer.BudgetExceeded(name)
	}
}

// finish fills the common fields, logs and reports.
func (a *Runner) finish(req *Request, p *Planned, r *models.ProviderResult, started time.Time, log *slog.Logger) *models.ProviderResult {
	info := p.Info
	r.Provider = p.Provider.Name()
	r.Kind = info.Kind
	if r.Adapter == "" {
		r.Adapter = p.Provider.Version()
	}

	if !r.Reused {
		if r.Started == 0 {
			r.Started = started.UnixMilli()
		}
		r.Finished = time.Now().UnixMilli()
		r.ElapsedMS = r.Finished - r.Started
		r.Attempts = max(r.Attempts, 1)
	}

	if r.Status == models.StatusSkipped || r.Status == models.StatusDisabled || r.Status == models.StatusUnavailable {
		r.Attempts = 0
	}

	if !p.Raw {
		r.Raw = nil
	}

	sanitize(r)

	elapsed := time.Since(started)
	if log != nil {
		attrs := []any{"provider", r.Provider, "status", string(r.Status), "elapsed_ms", r.ElapsedMS}
		if r.Cost != nil {
			attrs = append(attrs, "cost_usd", r.Cost.Amount)
		}
		if r.Reused {
			attrs = append(attrs, "reused", true)
		}
		if r.Error != nil {
			attrs = append(attrs, "error_code", r.Error.Code, "error", r.Error.Message)
		}
		log.Info("provider finished", attrs...)
	}

	if a.Observer != nil {
		a.Observer.ProviderFinished(r, elapsed)
	}

	return r
}

// sanitize drops NaN and Inf from the published maps.
func sanitize(r *models.ProviderResult) {
	r.Features = clean(r.Features)
	r.Data = clean(r.Data)
}

// clean copies m without NaN or Inf numbers.
func clean(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}

	out := make(map[string]any, len(m))
	for k, v := range m {
		switch x := v.(type) {
		case float64:
			if math.IsNaN(x) || math.IsInf(x, 0) {
				out[k] = nil
				continue
			}
		case float32:
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				out[k] = nil
				continue
			}
		case map[string]any:
			out[k] = clean(x)
			continue
		}

		out[k] = v
	}

	return out
}

// init makes the device semaphores.
func (a *Runner) init() {
	a.cpu = make(chan struct{}, max(a.CPU, 1))
	a.gpu = make(chan struct{}, max(a.GPU, 1))
}

// device takes a cpu or gpu slot shared by every job of the instance.
func (a *Runner) device(ctx context.Context, device string) (func(), error) {
	var sem chan struct{}
	switch device {
	case "cpu":
		sem = a.cpu
	case "gpu", "cuda":
		sem = a.gpu
	default:
		return func() {}, nil
	}

	select {
	case sem <- struct{}{}:
		return func() { <-sem }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

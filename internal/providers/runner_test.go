package providers

import (
	"context"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/angels-you/air/internal/pricing"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/models/section"
)

func pf(v float64) *float64 { return &v }

func request() *Request {
	return &Request{Job: &models.Job{JobID: "job-1"}, Options: models.DefaultOptions(), SHA256: "sha"}
}

func planOf(ps ...Provider) *Plan {
	p := &Plan{}
	for _, x := range ps {
		p.Run = append(p.Run, &Planned{Provider: x, Info: Describe(x)})
	}
	return p
}

func localInfo() Info { return Info{Kind: models.KindLocal, Verified: true, Free: true} }

func sleeper(d time.Duration, active, peak *atomic.Int32) func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
	return func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		n := active.Add(1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		defer active.Add(-1)

		select {
		case <-time.After(d):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		return &models.ProviderResult{Status: models.StatusComplete}, nil
	}
}

func TestRunnerConcurrent(t *testing.T) {
	var active, peak atomic.Int32
	var list []Provider
	for i := 0; i < 4; i++ {
		list = append(list, &fake{name: fmt.Sprint("p", i), info: localInfo(), analyze: sleeper(200*time.Millisecond, &active, &peak)})
	}

	r := &Runner{ProviderConcurrency: 4}
	started := time.Now()
	res := r.Run(context.Background(), request(), planOf(list...), &pricing.Budget{}, Deadlines{}, nil)
	elapsed := time.Since(started)

	if elapsed > 700*time.Millisecond {
		t.Errorf("providers did not run in parallel: %v", elapsed)
	}
	if peak.Load() < 2 {
		t.Errorf("peak concurrency %d", peak.Load())
	}
	for i := 0; i < 4; i++ {
		x := res.Get(fmt.Sprint("p", i))
		if x == nil || x.Status != models.StatusComplete || x.Attempts != 1 || x.Cost == nil || x.Cost.Amount != 0 || x.Cost.Basis != "local" {
			t.Errorf("p%d = %+v", i, x)
		}
	}
}

func TestRunnerConcurrencyLimit(t *testing.T) {
	var active, peak atomic.Int32
	var list []Provider
	for i := 0; i < 6; i++ {
		list = append(list, &fake{name: fmt.Sprint("p", i), info: localInfo(), analyze: sleeper(50*time.Millisecond, &active, &peak)})
	}

	r := &Runner{ProviderConcurrency: 2}
	r.Run(context.Background(), request(), planOf(list...), &pricing.Budget{}, Deadlines{}, nil)
	if peak.Load() > 2 {
		t.Errorf("ProviderConcurrency 2 exceeded: %d", peak.Load())
	}

	// a shared cpu slot
	active.Store(0)
	peak.Store(0)
	list = nil
	for i := 0; i < 4; i++ {
		info := localInfo()
		info.Device = "cpu"
		list = append(list, &fake{name: fmt.Sprint("c", i), info: info, analyze: sleeper(30*time.Millisecond, &active, &peak)})
	}
	r = &Runner{ProviderConcurrency: 4, CPU: 1}
	r.Run(context.Background(), request(), planOf(list...), &pricing.Budget{}, Deadlines{}, nil)
	if peak.Load() != 1 {
		t.Errorf("CPU 1: peak %d", peak.Load())
	}
}

func blockUntilDone(ctx context.Context, req *Request) (*models.ProviderResult, error) {
	<-ctx.Done()
	return nil, ctx.Err()
}

func TestRunnerProviderTimeout(t *testing.T) {
	info := localInfo()
	info.Timeout = 50 * time.Millisecond
	slow := &fake{name: "slow", info: info, analyze: blockUntilDone}
	fast := &fake{name: "fast", info: localInfo()}

	r := &Runner{ProviderConcurrency: 4}
	res := r.Run(context.Background(), request(), planOf(slow, fast), &pricing.Budget{}, Deadlines{}, nil)

	s := res.Get("slow")
	if s.Status != models.StatusTimeout || s.Error.Code != models.CodeTimeout {
		t.Errorf("slow = %+v", s)
	}
	if res.Get("fast").Status != models.StatusComplete {
		t.Error("one timeout must not cancel the others")
	}
}

func TestRunnerDefaultTimeout(t *testing.T) {
	api := &fake{name: "api", info: Info{Kind: models.KindAPI, Verified: true, Free: true}, analyze: blockUntilDone}
	loc := &fake{name: "loc", info: localInfo(), analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		select {
		case <-time.After(150 * time.Millisecond):
			return &models.ProviderResult{}, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}}

	r := &Runner{ProviderConcurrency: 4, DefaultTimeout: 50 * time.Millisecond}
	res := r.Run(context.Background(), request(), planOf(api, loc), &pricing.Budget{}, Deadlines{}, nil)
	if res.Get("api").Status != models.StatusTimeout {
		t.Errorf("api without timeout gets DefaultTimeout: %+v", res.Get("api"))
	}
	if res.Get("loc").Status != models.StatusComplete {
		t.Errorf("a local provider is not bound by DefaultTimeout: %+v", res.Get("loc"))
	}
}

func TestRunnerStageDeadline(t *testing.T) {
	analyzer := &fake{name: "analyzer", info: localInfo(), analyze: blockUntilDone}

	var sawAnalyzer atomic.Bool
	aggInfo := localInfo()
	aggInfo.Stage = StageAggregate
	agg := &fake{name: "agg", info: aggInfo, analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		sawAnalyzer.Store(req.Results.Get("analyzer") != nil)
		return &models.ProviderResult{}, nil
	}}

	var stages []Stage
	var mu sync.Mutex
	progress := func(stage Stage, done, failed, total int) {
		mu.Lock()
		stages = append(stages, stage)
		mu.Unlock()
	}

	r := &Runner{ProviderConcurrency: 4}
	started := time.Now()
	res := r.Run(context.Background(), request(), planOf(agg, analyzer), &pricing.Budget{}, Deadlines{Analyze: time.Now().Add(100 * time.Millisecond)}, progress)

	if time.Since(started) > 2*time.Second {
		t.Error("stage deadline not applied")
	}
	if res.Get("analyzer").Status != models.StatusTimeout {
		t.Errorf("analyzer = %+v", res.Get("analyzer"))
	}
	if res.Get("agg").Status != models.StatusComplete || !sawAnalyzer.Load() {
		t.Errorf("aggregate stage must run after the analyze stage ends: %+v", res.Get("agg"))
	}

	mu.Lock()
	defer mu.Unlock()
	if len(stages) != 2 || stages[0] != StageAnalyze || stages[1] != StageAggregate {
		t.Errorf("progress stages = %v", stages)
	}
}

func TestRunnerSoftDependency(t *testing.T) {
	var demucsDone atomic.Bool
	demucs := &fake{name: "demucs", info: localInfo(), analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		time.Sleep(80 * time.Millisecond)
		demucsDone.Store(true)
		r := &models.ProviderResult{Status: models.StatusComplete}
		r.Ensure().Artifacts = map[string]string{"vocals": "/job/stems/vocals.wav"}
		return r, nil
	}}

	wInfo := localInfo()
	wInfo.After = []string{"demucs", "notplanned", "whisper"}
	var stem atomic.Value
	whisper := &fake{name: "whisper", info: wInfo, analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		if !demucsDone.Load() {
			t.Error("whisper started before demucs ended")
		}
		stem.Store(req.Results.Artifact("demucs", "vocals"))
		return &models.ProviderResult{}, nil
	}}

	r := &Runner{ProviderConcurrency: 4}
	r.Run(context.Background(), request(), planOf(whisper, demucs), &pricing.Budget{}, Deadlines{}, nil)
	if stem.Load() != "/job/stems/vocals.wav" {
		t.Errorf("artifact = %v", stem.Load())
	}

	// a failed dependency does not block
	demucs.analyze = func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		return nil, fmt.Errorf("boom")
	}
	demucsDone.Store(true)
	res := r.Run(context.Background(), request(), planOf(whisper, demucs), &pricing.Budget{}, Deadlines{}, nil)
	if res.Get("demucs").Status != models.StatusFailed || res.Get("whisper").Status != models.StatusComplete {
		t.Errorf("failed dependency: %+v %+v", res.Get("demucs"), res.Get("whisper"))
	}
}

// TestRunnerAlternatives waits for the first planned alternative only:
// the sections come from songformer and nobody waits for the second alternative.
func TestRunnerAlternatives(t *testing.T) {
	var fastDone, slowDone atomic.Bool
	sections := func(name string, d time.Duration, flag *atomic.Bool) *fake {
		return &fake{name: name, info: localInfo(), analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
			time.Sleep(d)
			flag.Store(true)
			r := &models.ProviderResult{Status: models.StatusComplete}
			r.Ensure().Structure = []models.Section{{Start: 0, End: 10, Label: section.Type(name)}}
			return r, nil
		}}
	}
	songformer := sections("songformer", 60*time.Millisecond, &fastDone)
	other := sections(models.StructureGPT, 400*time.Millisecond, &slowDone)

	info := localInfo()
	info.AfterAny = []string{models.SongFormer, models.StructureGPT}
	var from atomic.Value
	var early atomic.Bool
	clip := &fake{name: "clip", info: info, analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		early.Store(!slowDone.Load())
		if s := Sections(req); len(s) > 0 {
			from.Store(string(s[0].Label))
		}
		return &models.ProviderResult{}, nil
	}}

	r := &Runner{ProviderConcurrency: 4}
	r.Run(context.Background(), request(), planOf(clip, other, songformer), &pricing.Budget{}, Deadlines{}, nil)
	if from.Load() != "songformer" || !fastDone.Load() || !early.Load() {
		t.Errorf("sections from %v, songformer done %v, started before other ended %v", from.Load(), fastDone.Load(), early.Load())
	}

	// without songformer in the plan the next alternative is waited for
	from, slowDone = atomic.Value{}, atomic.Bool{}
	r.Run(context.Background(), request(), planOf(clip, other), &pricing.Budget{}, Deadlines{}, nil)
	if from.Load() != models.StructureGPT || early.Load() {
		t.Errorf("sections from %v, started before other ended %v", from.Load(), early.Load())
	}

	// none planned: no wait and no sections
	from = atomic.Value{}
	r.Run(context.Background(), request(), planOf(clip), &pricing.Budget{}, Deadlines{}, nil)
	if from.Load() != nil || Sections(nil) != nil {
		t.Errorf("sections from %v", from.Load())
	}
}

func TestRunnerPanic(t *testing.T) {
	bad := &fake{name: "bad", info: localInfo(), analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		panic("adapter bug")
	}}
	nothing := &fake{name: "nothing", info: localInfo(), analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		return nil, nil
	}}

	r := &Runner{ProviderConcurrency: 2}
	res := r.Run(context.Background(), request(), planOf(bad, nothing, &fake{name: "good", info: localInfo()}), &pricing.Budget{}, Deadlines{}, nil)

	b := res.Get("bad")
	if b.Status != models.StatusFailed || b.Error.Code != models.CodeInternal {
		t.Errorf("panic = %+v", b)
	}
	if res.Get("nothing").Status != models.StatusFailed {
		t.Errorf("nil result = %+v", res.Get("nothing"))
	}
	if res.Get("good").Status != models.StatusComplete {
		t.Error("a panic stopped the others")
	}
}

func TestRunnerIgnoresContext(t *testing.T) {
	info := localInfo()
	info.Timeout = 50 * time.Millisecond
	stubborn := &fake{name: "stubborn", info: info, analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		time.Sleep(3 * time.Second)
		return &models.ProviderResult{}, nil
	}}

	r := &Runner{ProviderConcurrency: 1, Grace: 50 * time.Millisecond}
	started := time.Now()
	res := r.Run(context.Background(), request(), planOf(stubborn), &pricing.Budget{}, Deadlines{}, nil)

	if e := time.Since(started); e > time.Second {
		t.Errorf("not cut after Grace: %v", e)
	}
	if res.Get("stubborn").Status != models.StatusTimeout {
		t.Errorf("stubborn = %+v", res.Get("stubborn"))
	}
}

func TestRunnerCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	p := &fake{name: "p", info: localInfo(), analyze: func(c context.Context, req *Request) (*models.ProviderResult, error) {
		cancel()
		<-c.Done()
		return nil, c.Err()
	}}

	res := (&Runner{}).Run(ctx, request(), planOf(p), &pricing.Budget{}, Deadlines{}, nil)
	x := res.Get("p")
	if x.Status != models.StatusFailed || x.Error.Code != models.CodeCancelled {
		t.Errorf("cancelled = %+v", x)
	}
}

func paid(name string, stage Stage, required bool, calls *atomic.Int32) *priced {
	return &priced{
		fake: &fake{name: name, info: Info{Kind: models.KindAPI, Verified: true, SendsData: true, Stage: stage, Required: required}, analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
			if calls != nil {
				calls.Add(1)
			}
			time.Sleep(5 * time.Millisecond)
			return &models.ProviderResult{Model: "m", Usage: &models.Usage{Requests: 1}}, nil
		}},
		model: "m",
		usage: &models.Usage{Requests: 1},
	}
}

func table(prices map[string]float64) *pricing.Table {
	t := &pricing.Table{Currency: "USD"}
	for name, v := range prices {
		t.Prices = append(t.Prices, pricing.Price{Provider: name, Model: "*", PerRequest: pf(v)})
	}
	return t
}

func TestRunnerBudgetConcurrent(t *testing.T) {
	prices := map[string]float64{"openai_summary": 0.3}
	var list []Provider
	for i := 0; i < 20; i++ {
		name := fmt.Sprint("api", i)
		prices[name] = 0.1
		list = append(list, paid(name, StageAnalyze, false, nil))
	}
	list = append(list, paid("openai_summary", StageAggregate, true, nil))

	budget := &pricing.Budget{Limit: 1}
	r := &Runner{ProviderConcurrency: 20, Pricing: table(prices), StrictBudget: true}
	res := r.Run(context.Background(), request(), planOf(list...), budget, Deadlines{}, nil)

	ran, refused := 0, 0
	for i := 0; i < 20; i++ {
		x := res.Get(fmt.Sprint("api", i))
		switch {
		case x.Status == models.StatusComplete:
			ran++
		case x.Status == models.StatusSkipped && x.Error.Code == models.CodeBudgetExceeded:
			refused++
			if x.Attempts != 0 {
				t.Errorf("refused provider has attempts: %+v", x)
			}
		default:
			t.Errorf("api%d = %+v", i, x)
		}
	}

	if ran != 7 || refused != 13 {
		t.Errorf("ran %d refused %d, want 7 and 13 (0.3 held for the summary)", ran, refused)
	}
	if s := res.Get("openai_summary"); s.Status != models.StatusComplete || s.Cost == nil || math.Abs(s.Cost.Amount-0.3) > 1e-9 {
		t.Errorf("summary = %+v", s)
	}
	if budget.Spent() > 1+1e-9 {
		t.Errorf("spent %v over the limit", budget.Spent())
	}
	if math.Abs(budget.Spent()-1.0) > 1e-9 {
		t.Errorf("spent %v, want 1.0", budget.Spent())
	}
}

func TestRunnerSummaryHeldFirst(t *testing.T) {
	var calls atomic.Int32
	list := []Provider{paid("a", StageAnalyze, false, &calls), paid("b", StageAnalyze, false, &calls), paid("openai_summary", StageAggregate, true, nil)}

	budget := &pricing.Budget{Limit: 0.3}
	r := &Runner{ProviderConcurrency: 4, Pricing: table(map[string]float64{"a": 0.1, "b": 0.1, "openai_summary": 0.3})}
	res := r.Run(context.Background(), request(), planOf(list...), budget, Deadlines{}, nil)

	if calls.Load() != 0 {
		t.Errorf("analyzers took the summary budget: %d calls", calls.Load())
	}
	if res.Get("a").Error == nil || res.Get("a").Error.Code != models.CodeBudgetExceeded {
		t.Errorf("a = %+v", res.Get("a"))
	}
	if res.Get("openai_summary").Status != models.StatusComplete {
		t.Errorf("summary = %+v", res.Get("openai_summary"))
	}

	// a summary that does not fit is refused before anything runs
	budget = &pricing.Budget{Limit: 0.1}
	res = r.Run(context.Background(), request(), planOf(paid("openai_summary", StageAggregate, true, &calls)), budget, Deadlines{}, nil)
	if s := res.Get("openai_summary"); s.Status != models.StatusSkipped || s.Error.Code != models.CodeBudgetExceeded {
		t.Errorf("summary over budget = %+v", s)
	}
}

func TestRunnerStrictUnknownPrice(t *testing.T) {
	noEstimate := &fake{name: "noest", info: Info{Kind: models.KindAPI, Verified: true, SendsAudio: true}}
	nullPrice := paid("nullprice", StageAnalyze, false, nil)
	summary := paid("openai_summary", StageAggregate, true, nil)
	tb := &pricing.Table{Prices: []pricing.Price{{Provider: "nullprice", Model: "*"}}}

	r := &Runner{ProviderConcurrency: 4, Pricing: tb, StrictBudget: true}
	res := r.Run(context.Background(), request(), planOf(noEstimate, nullPrice, summary), &pricing.Budget{Limit: 1}, Deadlines{}, nil)

	for _, n := range []string{"noest", "nullprice", "openai_summary"} {
		x := res.Get(n)
		if x.Status != models.StatusSkipped || x.Error.Code != models.CodePriceUnknown {
			t.Errorf("%s = %+v", n, x)
		}
	}
	if noEstimate.calls.Load() != 0 || nullPrice.calls.Load() != 0 || summary.calls.Load() != 0 {
		t.Error("an unpriced provider was called in strict mode")
	}

	// not strict: it runs, with an unknown cost
	noEstimate2 := &fake{name: "noest", info: Info{Kind: models.KindAPI, Verified: true}, analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		return &models.ProviderResult{Usage: &models.Usage{Requests: 1}}, nil
	}}
	r = &Runner{ProviderConcurrency: 4, Pricing: tb}
	res = r.Run(context.Background(), request(), planOf(noEstimate2), &pricing.Budget{Limit: 1}, Deadlines{}, nil)
	x := res.Get("noest")
	if x.Status != models.StatusComplete || x.Cost != nil || len(x.Warnings) == 0 {
		t.Errorf("not strict = %+v", x)
	}
}

func TestRunnerStoreReuse(t *testing.T) {
	store := newStore()
	tb := table(map[string]float64{"paid": 0.05})
	var calls atomic.Int32

	r := &Runner{ProviderConcurrency: 2, Pricing: tb, StrictBudget: true, Store: store}

	// first delivery pays and stores
	b1 := &pricing.Budget{Limit: 1}
	res := r.Run(context.Background(), request(), planOf(paid("paid", StageAnalyze, false, &calls), &fake{name: "free", info: localInfo()}), b1, Deadlines{}, nil)
	if res.Get("paid").Status != models.StatusComplete || calls.Load() != 1 {
		t.Fatalf("first run = %+v", res.Get("paid"))
	}
	store.mu.Lock()
	saved := append([]string{}, store.saved...)
	store.mu.Unlock()
	if len(saved) != 1 || saved[0] != "paid" {
		t.Errorf("stored = %v (free providers are not stored)", saved)
	}

	// second delivery reuses it
	b2 := &pricing.Budget{Limit: 1}
	res = r.Run(context.Background(), request(), planOf(paid("paid", StageAnalyze, false, &calls)), b2, Deadlines{}, nil)
	x := res.Get("paid")
	if calls.Load() != 1 {
		t.Errorf("paid again: %d calls", calls.Load())
	}
	if !x.Reused || x.Status != models.StatusComplete {
		t.Errorf("reused = %+v", x)
	}
	if math.Abs(b2.Spent()-0.05) > 1e-9 {
		t.Errorf("reused cost settled: %v", b2.Spent())
	}

	// a different file is not reused
	req := request()
	req.SHA256 = "other"
	r.Run(context.Background(), req, planOf(paid("paid", StageAnalyze, false, &calls)), &pricing.Budget{Limit: 1}, Deadlines{}, nil)
	if calls.Load() != 2 {
		t.Errorf("result of another file reused: %d calls", calls.Load())
	}

	// a failed stored result is not reused
	store.results["job-1/paid/sha"] = &models.ProviderResult{Provider: "paid", Status: models.StatusFailed}
	r.Run(context.Background(), request(), planOf(paid("paid", StageAnalyze, false, &calls)), &pricing.Budget{Limit: 1}, Deadlines{}, nil)
	if calls.Load() != 3 {
		t.Errorf("failed result reused: %d calls", calls.Load())
	}
}

func asyncProvider(doneAfter int, timeout time.Duration) *asyncFake {
	return &asyncFake{fake: &fake{name: "async", info: Info{Kind: models.KindAPI, Verified: true, Free: true, Timeout: timeout}}, doneAfter: doneAfter}
}

func TestRunnerAsync(t *testing.T) {
	store := newStore()
	p := asyncProvider(3, 0)

	r := &Runner{ProviderConcurrency: 1, Store: store}
	res := r.Run(context.Background(), request(), planOf(p), &pricing.Budget{}, Deadlines{}, nil)

	x := res.Get("async")
	if x.Status != models.StatusComplete || x.Data["external_id"] != "ext-new" {
		t.Errorf("async = %+v", x)
	}
	if p.submits.Load() != 1 || p.polls.Load() != 3 || p.cancels.Load() != 0 {
		t.Errorf("submits %d polls %d cancels %d", p.submits.Load(), p.polls.Load(), p.cancels.Load())
	}
	if p.calls.Load() != 0 {
		t.Error("Analyze called for an async provider")
	}
	if id, _ := store.LoadAsync(context.Background(), "job-1", "async"); id != "" {
		t.Errorf("external id not cleared: %q", id)
	}
}

func TestRunnerAsyncRecovery(t *testing.T) {
	store := newStore()
	store.SaveAsync(context.Background(), "job-1", "async", "ext-old")
	p := asyncProvider(1, 0)

	r := &Runner{ProviderConcurrency: 1, Store: store}
	res := r.Run(context.Background(), request(), planOf(p), &pricing.Budget{}, Deadlines{}, nil)

	if p.submits.Load() != 0 {
		t.Error("a stored external id must be polled, not submitted again")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.polledID) != 1 || p.polledID[0] != "ext-old" {
		t.Errorf("polled %v", p.polledID)
	}
	if res.Get("async").Data["external_id"] != "ext-old" {
		t.Errorf("result = %+v", res.Get("async"))
	}
}

func TestRunnerAsyncTimeoutCancels(t *testing.T) {
	store := newStore()
	p := asyncProvider(0, 80*time.Millisecond)

	r := &Runner{ProviderConcurrency: 1, Store: store, Grace: time.Second}
	res := r.Run(context.Background(), request(), planOf(p), &pricing.Budget{}, Deadlines{}, nil)

	if res.Get("async").Status != models.StatusTimeout {
		t.Errorf("async timeout = %+v", res.Get("async"))
	}
	p.mu.Lock()
	canceled := append([]string{}, p.canceled...)
	p.mu.Unlock()
	if len(canceled) != 1 || canceled[0] != "ext-new" {
		t.Errorf("cancelled %v", canceled)
	}
	if id, _ := store.LoadAsync(context.Background(), "job-1", "async"); id != "" {
		t.Errorf("id kept after cancel: %q", id)
	}
}

func TestRunnerRefusedAndSanitized(t *testing.T) {
	p := &fake{name: "p", info: localInfo(), analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
		return &models.ProviderResult{
			Raw:      []byte(`{"secret":1}`),
			Features: map[string]any{"nan": math.NaN(), "inf": float32(math.Inf(1)), "ok": 1.5, "nested": map[string]any{"x": math.Inf(-1)}},
		}, nil
	}}

	plan := planOf(p)
	plan.Refused = []*models.ProviderResult{{Provider: "blocked", Status: models.StatusSkipped}}

	res := (&Runner{}).Run(context.Background(), request(), plan, &pricing.Budget{}, Deadlines{}, nil)

	if res.Get("blocked") == nil {
		t.Error("refusals must be in the results")
	}
	x := res.Get("p")
	if x.Raw != nil {
		t.Error("raw kept without Planned.Raw")
	}
	if x.Features["nan"] != nil || x.Features["inf"] != nil || x.Features["ok"] != 1.5 || x.Features["nested"].(map[string]any)["x"] != nil {
		t.Errorf("features = %v", x.Features)
	}
	if x.Provider != "p" || x.Adapter != "test" || x.Kind != models.KindLocal || x.Finished < x.Started {
		t.Errorf("common fields = %+v", x)
	}
}

// TestStructureTimeout leaves enough time for math after the GPT deadline.
func TestStructureTimeout(t *testing.T) {
	gpt := &fake{name: models.StructureGPT, info: localInfo(), analyze: blockUntilDone}
	info := localInfo()
	info.After = []string{models.StructureGPT}
	fallback := &fake{name: models.StructureMath, info: info}
	runner := &Runner{ProviderConcurrency: 1}
	dl := Deadlines{Analyze: time.Now().Add(time.Second)}
	res := runner.Run(t.Context(), request(), planOf(gpt, fallback), &pricing.Budget{}, dl, nil)
	if res.Get(models.StructureGPT).Status != models.StatusTimeout || res.Get(models.StructureMath).Status != models.StatusComplete {
		t.Fatal(res.All())
	}
}

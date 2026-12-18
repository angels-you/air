// Package providers is the provider framework of AIR: the Provider
// interface every analyzer implements, the Registry that knows which
// providers exist and may run, the Planner that turns a job into the
// list of providers to run, and the Runner that executes them in
// parallel with their dependencies, budget, concurrency limits and
// timeouts. A new provider is a new package with a type implementing
// Provider plus one Register call in cmd: nothing here changes.
package providers

import (
	"context"
	"log/slog"
	"sync"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/models"
)

// Provider is one analyzer.
type Provider interface {
	Name() string
	Version() string // adapter version
	Enabled() bool   // enabled by the configuration
	Capabilities() []models.Capability

	// Analyze runs the provider. A provider that cannot run returns a
	// result with status skipped or unavailable; a failure is an error or
	// a failed result. Analyze never fakes a success.
	Analyze(ctx context.Context, req *Request) (*models.ProviderResult, error)
}

// Describer tells the runner how to schedule a provider. A provider
// without it is an analysis stage api provider without dependencies.
type Describer interface {
	Info() Info
}

// Stage orders providers: every provider of a stage ends (or times out)
// before the next stage starts.
type Stage int

const (
	StageAnalyze   Stage = iota // every analyzer
	StageAggregate              // openai_summary
	StageEmbed                  // text embeddings of the summary and lyrics
)

// Info is the scheduling description of a provider.
type Info struct {
	Kind  models.Kind
	Stage Stage

	// After are soft dependencies: when planned, they finish first and
	// their results are in Request.Results (whisper after demucs)
	After []string

	// AfterCapability waits for all planned sources of the input in this stage.
	AfterCapability models.Capability

	// AfterAny are alternatives for one thing (the structure of the track
	// from songformer or allinone), the preferred first: only the first
	// that is planned is waited for
	AfterAny []string

	// Audio are the derived files the provider reads, prepared once per
	// job and shared (documentation and pre-warming)
	Audio []audio.Spec

	Device     string // cpu or gpu for local inference; empty: network bound
	SendsAudio bool   // the audio leaves Music Angels infrastructure
	SendsData  bool   // metadata or analysis results leave it
	Verified   bool   // checked against the official documentation
	Required   bool   // a mandatory stage: ffmpeg, structure-math, openai_summary
	Free       bool   // no external price (local tools, free catalogs)

	Timeout time.Duration // one Analyze call, 0: the stage deadline only
}

// Checker validates the configuration and credentials of an enabled
// provider; an error makes it unavailable without a request.
type Checker interface {
	Check() error
}

// HealthChecker answers a health check (readiness, /ready details).
type HealthChecker interface {
	Health(ctx context.Context) error
}

// Estimator is the expected usage of one call, priced before the call to
// reserve budget. A provider without it is free when Info.Free, unknown
// otherwise.
type Estimator interface {
	Estimate(req *Request) (model string, usage *models.Usage)
}

// Async is an api with submit, poll and cancel. The runner stores the
// external id (KV) so a redelivered job polls the same analysis instead
// of paying for a new one.
type Async interface {
	Submit(ctx context.Context, req *Request) (externalID string, err error)
	Poll(ctx context.Context, req *Request, externalID string) (res *models.ProviderResult, done bool, err error)
	Cancel(ctx context.Context, externalID string) error
	PollInterval() time.Duration
}

// Request is what every provider of one job gets.
type Request struct {
	Job      *models.Job
	Options  models.Options
	Profile  string
	Language string

	Probe    *audio.Probe
	Original string // local path of the original, read only
	SHA256   string
	Size     int64
	Dir      string // the job folder
	Prep     *audio.Preparer

	Technical *models.Technical
	Results   *Results // results of the providers that already ended

	// IdempotencyKey of the provider call, stable across deliveries
	IdempotencyKey string

	// Changed is called after every result put in Results (a provider
	// ended or was refused), from the goroutine of that provider: it must
	// not block. The parts of the report are published from it.
	Changed func()

	Log *slog.Logger
}

// changed tells that Results has one more result.
func (a *Request) changed() {
	if a.Changed != nil {
		a.Changed()
	}
}

// Duration of the track in seconds.
func (a *Request) Duration() float64 {
	if a.Job != nil && a.Job.WaveformOnly() {
		return *a.Job.Technical.Duration
	}
	if a.Probe == nil {
		return 0
	}

	return a.Probe.Duration
}

// Results are the finished provider results of one job; safe for
// concurrent use.
type Results struct {
	mu                sync.RWMutex
	list              map[string]*models.ProviderResult
	generatedEnvelope []float64
}

// NewResults is an empty set.
func NewResults() *Results {
	return &Results{list: map[string]*models.ProviderResult{}}
}

// Put stores a result.
func (a *Results) Put(r *models.ProviderResult) {
	a.mu.Lock()
	defer a.mu.Unlock()

	a.list[r.Provider] = r
}

// Get is the result of a provider, nil when it has not ended.
func (a *Results) Get(name string) *models.ProviderResult {
	a.mu.RLock()
	defer a.mu.RUnlock()

	return a.list[name]
}

// Useful is the result of a provider when it carries results.
func (a *Results) Useful(name string) *models.ProviderResult {
	r := a.Get(name)
	if r == nil || !r.Status.Useful() {
		return nil
	}

	return r
}

// StructureLocal lists the audio models limited to ten minutes.
var StructureLocal = []string{models.SongFormer, "allinone", models.RunpodBundle}

// StructureReady waits for the last planned step of the fallback chain.
var StructureReady = []string{models.StructureMath, models.StructureGPT, models.SongFormer}

// Sections selects the preferred sections for a clip.
func Sections(req *Request) []models.Section {
	if req == nil || req.Results == nil {
		return nil
	}
	return req.Results.Sections()
}

// Sections returns the first usable result in priority order.
func (a *Results) Sections() []models.Section {
	for _, name := range models.StructureOrder {
		if r := a.Useful(name); r != nil && r.Out != nil && len(r.Out.Structure) > 0 {
			return r.Out.Structure
		}
	}
	return nil
}

// Envelope prefers supplied peaks unless their file hash contradicts the probe.
func (a *Request) Envelope() []float64 {
	bee := a.Job.Technical
	match := a.Job.WaveformOnly() || bee == nil || bee.SHA256 == "" || a.SHA256 == "" || bee.SHA256 == a.SHA256
	if peaks := a.Job.Waveform; len(peaks) > 0 && match {
		wave := make([]float64, len(peaks))
		for i, v := range peaks {
			wave[i] = float64(v) / 255
		}
		return wave
	}
	if a.Results != nil {
		f := a.Results.Useful(FFmpeg)
		if f != nil && f.Out != nil && f.Out.Technical != nil && len(f.Out.Technical.Envelope) > 0 {
			return f.Out.Technical.Envelope
		}
		a.Results.mu.RLock()
		defer a.Results.mu.RUnlock()
		return a.Results.generatedEnvelope
	}
	return nil
}

// PrepareEnvelope measures the original only if neither Bee nor the technical pass supplied an envelope.
// The subsequent math fallback reuses the measurement.
func (a *Request) PrepareEnvelope(ctx context.Context) ([]float64, error) {
	wave := a.Envelope()
	if len(wave) > 0 || a.Prep == nil || a.Prep.Tools == nil || a.Original == "" {
		return wave, nil
	}
	t, err := a.Prep.Tools.Measure(ctx, a.Original, a.Probe, a.Dir)
	if err != nil {
		return nil, err
	}
	if a.Results != nil {
		a.Results.mu.Lock()
		a.Results.generatedEnvelope = t.Envelope
		a.Results.mu.Unlock()
	}
	return t.Envelope, nil
}

// All is a snapshot of every result.
func (a *Results) All() map[string]*models.ProviderResult {
	a.mu.RLock()
	defer a.mu.RUnlock()

	out := make(map[string]*models.ProviderResult, len(a.list))
	for k, v := range a.list {
		out[k] = v
	}

	return out
}

// Artifact is a local file another provider wrote (a stem), "" when none.
func (a *Results) Artifact(provider, name string) string {
	r := a.Useful(provider)
	if r == nil || r.Out == nil {
		return ""
	}

	return r.Out.Artifacts[name]
}

// Describe is the Info of p, the defaults without a Describer.
func Describe(p Provider) Info {
	d, ok := p.(Describer)
	if !ok {
		return Info{Kind: models.KindAPI, SendsAudio: true}
	}

	return d.Info()
}

// NewResult is an empty result of p, started now.
func NewResult(p Provider, status models.Status) *models.ProviderResult {
	info := Describe(p)

	return &models.ProviderResult{
		Provider: p.Name(),
		Kind:     info.Kind,
		Adapter:  p.Version(),
		Status:   status,
		Started:  time.Now().UnixMilli(),
	}
}

// Skip is a result of p that did not run, with the reason.
func Skip(p Provider, status models.Status, code, message string) *models.ProviderResult {
	r := NewResult(p, status)
	r.Finished = r.Started
	r.Error = models.NewError(code, message, false, nil)

	return r
}

// Fail is a failed result of p.
func Fail(p Provider, err error) *models.ProviderResult {
	r := NewResult(p, models.StatusFailed)
	r.Error = models.AsError(err)

	return r
}

// Has reports whether p declares capability c.
func Has(p Provider, c models.Capability) bool {
	for _, x := range p.Capabilities() {
		if x == c {
			return true
		}
	}

	return false
}

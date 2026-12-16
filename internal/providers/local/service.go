package local

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/runpod"
	"github.com/angels-you/air/models"
)

// ServiceConfig are the keys of one model service of services/
// (CLAP_ENABLED, CLAP_URL, ...). Every model is its own container; AIR
// uploads the prepared audio to it over a private network.
type ServiceConfig struct {
	Enabled bool          `env:"ENABLED"`
	URL     string        `env:"URL"`     // http://air-clap:8080
	APIKey  string        `env:"API_KEY"` // optional bearer token of the service
	Model   string        `env:"MODEL"`
	Device  string        `env:"DEVICE"`
	Timeout time.Duration `env:"TIMEOUT"`
}

// Output is what the adapter of a service returns: the answer of its
// client mapped to the common shape parse() understands.
//
// Data keys read by parse: genres, subgenres, moods, instruments, vocals,
// activities, eras, tags ([{"label","score"}], with "score_type"), beats,
// downbeats ([seconds]), structure ([{"start","end","label"}]) and lyrics
// ({"text","language","language_probability","segments":[{"start","end",
// "text","words":[{"start","end","word","probability"}]}]}). Everything
// else of Data and all of Features is kept as is for the summary.
type Output struct {
	Model        string
	LyricsModel  string
	Version      string
	Partial      bool // some optional part failed, see Warnings
	ElapsedMS    int64
	AudioSeconds *float64
	Features     map[string]any
	Data         map[string]any
	Embeddings   []models.Embedding
	Artifacts    map[string]string // name -> file inside the job folder
	Cut          *models.CutList   // condense only: the cut list for the other providers
	Warnings     []string
}

// Service is one provider backed by a model container.
type Service struct {
	name     string
	cfg      ServiceConfig
	caps     []models.Capability
	spec     audio.Spec
	after    []string
	verified bool
	remote   *runpod.Config

	// skip says the track has nothing for this model, before the
	// container is asked: a skipped result with this error
	skip func(req *providers.Request) *models.ProviderError

	// skips are the codes of a run error that say the same after the
	// container was asked: skipped, as too_long always is
	skips []string

	// input picks the file to send: the prepared original by default
	input func(ctx context.Context, req *providers.Request, s *Service) (*audio.File, string, error)

	// ping asks the container whether the model is loaded
	ping func(ctx context.Context) error

	// run sends f to the container and maps the answer
	run func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error)

	mu      sync.Mutex
	checked time.Time
	err     error
}

// Name of the provider.
func (a *Service) Name() string { return a.name }

// Version of the adapter.
func (a *Service) Version() string { return "2.0.0" }

// Enabled by <NAME>_ENABLED.
func (a *Service) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *Service) Capabilities() []models.Capability { return a.caps }

// Info of the provider.
func (a *Service) Info() providers.Info {
	device := strings.ToLower(a.cfg.Device)
	if device == "" || device == "auto" {
		device = "cpu"
	}
	if device == "cuda" {
		device = "gpu"
	}

	info := providers.Info{
		Kind:     models.KindLocal,
		Stage:    providers.StageAnalyze,
		After:    a.after,
		Audio:    []audio.Spec{a.spec},
		Device:   device,
		Verified: a.verified,
		Free:     true,
		Timeout:  a.cfg.Timeout,
	}
	if a.remote != nil {
		info.Kind, info.Device, info.SendsAudio, info.Free = models.KindAPI, "gpu", true, false
		info.Timeout = a.remote.Timeout
		if a.name == models.RunpodBundle {
			// The endpoint owns a queue independent of the local GPU semaphore.
			info.Device = "runpod"
		}
	}
	return info
}

// Estimate reserves the configured per-track price for a remote model.
// The runner bypasses pricing for free local services.
func (a *Service) Estimate(*providers.Request) (string, *models.Usage) {
	return a.cfg.Model, &models.Usage{Requests: 1}
}

// Check validates the service url.
func (a *Service) Check() error {
	if a.remote != nil {
		return a.remote.Check()
	}
	if strings.EqualFold(a.cfg.Device, "runpod") {
		return fmt.Errorf("Runpod transport is not available for %s", a.name)
	}
	u, err := url.Parse(a.cfg.URL)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return models.NewError(models.CodeProviderUnavailable, strings.ToUpper(a.name)+"_URL is not an http url", false, nil)
	}

	return nil
}

// Health asks the container, cached for 30 seconds.
func (a *Service) Health(ctx context.Context) error {
	if a.remote != nil {
		return a.Check()
	}
	a.mu.Lock()
	defer a.mu.Unlock()

	if !a.checked.IsZero() && time.Since(a.checked) < 30*time.Second {
		return a.err
	}

	hctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	err := a.ping(hctx)
	if err != nil {
		err = fmt.Errorf("%s service at %s: %s", a.name, a.cfg.URL, providers.Cut(err.Error(), 200))
	}

	// a cancelled job says nothing about the container
	if ctx.Err() == nil {
		a.checked, a.err = time.Now(), err
	}

	return err
}

// Analyze sends the prepared file to the container.
func (a *Service) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {

	// nothing for this model in the track: no request at all
	if a.skip != nil {
		if e := a.skip(req); e != nil {
			return providers.Skip(a, models.StatusSkipped, e.Code, e.Message), nil
		}
	}

	// the container must be up with the model loaded: unavailable, never a failure
	if err := a.Health(ctx); err != nil {
		return providers.Skip(a, models.StatusUnavailable, models.CodeModelUnavailable, err.Error()), nil
	}

	input := a.input
	if input == nil {
		input = original
	}

	f, source, err := input(ctx, req, a)
	if err != nil {
		// nothing for this model in the track: skipped, not a failure
		var perr *models.ProviderError
		if errors.As(err, &perr) && perr.Code == models.CodeNoVocals {
			return providers.Skip(a, models.StatusSkipped, perr.Code, perr.Message), nil
		}

		return nil, err
	}

	r := providers.NewResult(a, models.StatusComplete)
	started := time.Now()

	out, err := a.run(ctx, req, f)
	if err != nil {
		var perr *models.ProviderError
		if errors.As(err, &perr) && perr.Code == models.CodeModelUnavailable {
			return providers.Skip(a, models.StatusUnavailable, perr.Code, perr.Message), nil
		}

		// longer than the model takes: skipped, the track itself is fine
		if errors.As(err, &perr) && (perr.Code == models.CodeTooLong || slices.Contains(a.skips, perr.Code)) {
			return providers.Skip(a, models.StatusSkipped, perr.Code, perr.Message), nil
		}

		return nil, err
	}

	if out.Partial {
		r.Status = models.StatusPartial
	}
	if out.ElapsedMS == 0 {
		out.ElapsedMS = time.Since(started).Milliseconds()
	}

	r.Attempts = 1
	r.Model = out.Model
	if r.Model == "" {
		r.Model = a.cfg.Model
	}
	r.Version = out.Version
	r.Warnings = append(r.Warnings, out.Warnings...)
	r.Features = out.Features
	r.Data = providers.Sanitize(dropLarge(out.Data))

	seconds := f.Duration
	if out.AudioSeconds != nil {
		seconds = *out.AudioSeconds
	}
	r.AudioSeconds = providers.Seconds(seconds)

	// the window of the track, or the kept parts of a condensed version
	r.Segments = f.Analyzed(windowLabel(f.Spec))

	usage := &models.Usage{AudioSeconds: seconds}
	if a.remote != nil || a.Info().Device == "gpu" {
		usage.GPUSeconds = float64(out.ElapsedMS) / 1000
	} else {
		usage.CPUSeconds = float64(out.ElapsedMS) / 1000
	}
	if a.remote != nil {
		usage.Requests = 1
	}
	r.Usage = usage

	parse(r, out, a.name, req.SHA256, f.Spec.Start)
	r.Ensure().Cut = out.Cut

	// the times of a condensed version are not times of the track
	if f.Condensed() {
		trackTimes(r, f)
	}

	// artifacts must be files of this job
	for k, p := range out.Artifacts {
		if !inside(req.Dir, p) {
			r.Warn("artifact %s outside the job folder ignored", k)
			continue
		}

		if r.Out.Artifacts == nil {
			r.Out.Artifacts = map[string]string{}
		}
		r.Out.Artifacts[k] = p
	}

	if source != "" && r.Out.Lyrics != nil {
		if a.name == models.RunpodBundle {
			source = "vocals"
		}
		r.Out.Lyrics.Source = source
	}

	return r, nil
}

// original is the prepared file of the service spec from the original.
func original(ctx context.Context, req *providers.Request, s *Service) (*audio.File, string, error) {
	f, err := req.Prep.Get(ctx, s.spec)
	return f, "original", err
}

// condensed is the input of a model that needs to know what the track
// sounds like, not where: the condensed version of the service spec when
// the condense provider gave a cut this provider reads
// (providers.Condensed), else the prepared original, as without it. Set
// with after: providers.Condense.
func condensed(ctx context.Context, req *providers.Request, s *Service) (*audio.File, string, error) {
	if f := providers.Condensed(ctx, req, s.name, s.spec, 0); f != nil {
		return f, models.InputCondensed, nil
	}

	return original(ctx, req, s)
}

// trackTimes turns the times of a result made from the condensed file f
// into seconds of the track, and says on every embedding what the model
// heard. A beat is a point and always has its place; a section or the
// vector of a window that lies across a cut is no single part of the
// track and is dropped with a warning; a line of lyrics keeps its text
// and gets the places of its start and its end.
func trackTimes(r *models.ProviderResult, f *audio.File) {
	out := r.Ensure()

	for i := range out.Beats {
		out.Beats[i] = f.Source(out.Beats[i])
	}
	for i := range out.Downbeats {
		out.Downbeats[i] = f.Source(out.Downbeats[i])
	}

	dropped := 0

	sections := out.Structure[:0]
	for _, s := range out.Structure {
		span, ok := f.Span(s.Start, s.End)
		if !ok {
			dropped++
			continue
		}

		s.Start, s.End = span.Start, span.End
		sections = append(sections, s)
	}
	out.Structure = sections

	vectors := out.Embeddings[:0]
	for _, e := range out.Embeddings {
		e.Input = models.InputCondensed

		if e.Segment != nil {
			span, ok := f.Span(e.Segment.Start, e.Segment.End)
			if !ok {
				dropped++
				continue
			}

			e.Segment = &models.AnalyzedSegment{Start: span.Start, End: span.End, Label: e.Segment.Label}
		}

		vectors = append(vectors, e)
	}
	out.Embeddings = vectors

	if l := out.Lyrics; l != nil {
		for i := range l.Segments {
			s := &l.Segments[i]
			s.Start, s.End = f.Source(s.Start), f.Source(s.End)
			for j := range s.Words {
				s.Words[j].Start, s.Words[j].End = f.Source(s.Words[j].Start), f.Source(s.Words[j].End)
			}
		}
	}

	if dropped > 0 {
		r.Warn("%d timed results across a cut of the condensed audio dropped", dropped)
	}
}

// trackSpans rewrites a list of {"start","end",...} items of the
// condensed file f in seconds of the track: an item across a cut becomes
// one item for every part of the track it covers.
func trackSpans(list []any, f *audio.File) []any {
	out := make([]any, 0, len(list))
	for _, item := range list {
		m, _ := item.(map[string]any)
		start, ok1 := num(m["start"])
		end, ok2 := num(m["end"])
		if !ok1 || !ok2 {
			continue
		}

		for _, p := range f.Parts(start, end) {
			part := make(map[string]any, len(m))
			for k, v := range m {
				part[k] = v
			}

			part["start"], part["end"] = p.Start, p.End
			out = append(out, part)
		}
	}

	return out
}

// Vocals is the vocals stem of demucs in spec when there is one and it
// is preferred, else the original in spec; the second value names it.
func Vocals(ctx context.Context, req *providers.Request, spec audio.Spec, prefer bool) (*audio.File, string, error) {
	stem := req.Results.Artifact("demucs", "vocals")
	if prefer && stem != "" {
		s := spec
		s.Source = stem
		s.Label = "vocals"

		f, err := req.Prep.Get(ctx, s)
		if err == nil {
			return f, "vocals", nil
		}
	}

	f, err := req.Prep.Get(ctx, spec)
	return f, "original", err
}

// VocalsCondensed is Vocals for the provider name when it reads the
// condensed version: the same stem or original, cut by the cut list of
// the job. Without a cut for name it is Vocals.
func VocalsCondensed(ctx context.Context, req *providers.Request, name string, spec audio.Spec, prefer bool) (*audio.File, string, error) {
	if stem := req.Results.Artifact("demucs", "vocals"); prefer && stem != "" {
		s := spec
		s.Source = stem
		s.Label = "vocals"

		if f := providers.Condensed(ctx, req, name, s, 0); f != nil {
			return f, "vocals", nil
		}
	} else if f := providers.Condensed(ctx, req, name, spec, 0); f != nil {
		return f, "original", nil
	}

	return Vocals(ctx, req, spec, prefer)
}

// NoVocals is the skip of a vocal model when demucs separated the track
// and found no vocals: transcribing the noise of an empty stem takes
// many minutes and can only give nothing. nil when demucs did not run or
// heard vocals.
func NoVocals(req *providers.Request) error {
	if req == nil || req.Results == nil {
		return nil
	}

	r := req.Results.Useful("demucs")
	if r == nil {
		return nil
	}

	if detected, ok := r.Features["vocals_detected"].(bool); ok && !detected {
		return models.NewError(models.CodeNoVocals, "demucs found no vocals in the track: transcription not run", false, nil)
	}

	return nil
}

// Failure maps an error answer of a service (its http status and error
// code or text) to a provider error. status 0 is a transport error.
func Failure(status int, code, message string) *models.ProviderError {
	text := providers.Cut(message, 200)
	if status > 0 {
		text = fmt.Sprintf("http %d: %s", status, text)
	}

	switch {
	case status == 503 || code == "model_unavailable" || code == "not_ready":
		return models.NewError(models.CodeModelUnavailable, text, false, nil)
	case status == 429 || code == "busy":
		return models.NewError(models.CodeRateLimited, text, true, nil)
	case status == 408 || status == 504 || code == "timeout":
		return models.NewError(models.CodeTimeout, text, false, nil)
	case code == "too_long":
		return models.NewError(models.CodeTooLong, text, false, nil)
	case code == "too_short":
		return models.NewError(models.CodeTooShort, text, false, nil)
	case status == 400 || status == 413 || status == 415 || status == 422 || code == "invalid_audio":
		return models.NewError(models.CodeInvalidAudio, text, false, nil)
	case status == 0:
		return models.NewError(models.CodeProviderUnavailable, text, true, nil)
	}

	return models.NewError(models.CodeInternal, text, status >= 500, nil)
}

// windowLabel names the analyzed window.
func windowLabel(s audio.Spec) string {
	if s.Duration > 0 {
		return "window"
	}

	return "full"
}

// dropLarge removes the arrays the typed outputs already carry.
func dropLarge(data map[string]any) map[string]any {
	if data == nil {
		return nil
	}

	out := make(map[string]any, len(data))
	for k, v := range data {
		switch k {
		case "beats", "downbeats", "lyrics", "segments_embeddings", "structure":
			continue
		}

		out[k] = v
	}

	return out
}

// inside reports a path strictly inside root.
func inside(root, path string) bool {
	rel, err := filepath.Rel(filepath.Clean(root), filepath.Clean(path))
	return err == nil && rel != "." && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

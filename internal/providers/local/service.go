package local

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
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
	Version      string
	Partial      bool // some optional part failed, see Warnings
	ElapsedMS    int64
	AudioSeconds *float64
	Features     map[string]any
	Data         map[string]any
	Embeddings   []models.Embedding
	Artifacts    map[string]string // name -> file inside the job folder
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

	return providers.Info{
		Kind:     models.KindLocal,
		Stage:    providers.StageAnalyze,
		After:    a.after,
		Audio:    []audio.Spec{a.spec},
		Device:   device,
		Verified: a.verified,
		Free:     true,
		Timeout:  a.cfg.Timeout,
	}
}

// Check validates the service url.
func (a *Service) Check() error {
	u, err := url.Parse(a.cfg.URL)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return models.NewError(models.CodeProviderUnavailable, strings.ToUpper(a.name)+"_URL is not an http url", false, nil)
	}

	return nil
}

// Health asks the container, cached for 30 seconds.
func (a *Service) Health(ctx context.Context) error {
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
		if errors.As(err, &perr) && perr.Code == models.CodeTooLong {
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
	r.Segments = []models.AnalyzedSegment{{Start: f.Spec.Start, End: f.Spec.Start + f.Duration, Label: windowLabel(f.Spec)}}

	usage := &models.Usage{AudioSeconds: seconds}
	if a.Info().Device == "gpu" {
		usage.GPUSeconds = float64(out.ElapsedMS) / 1000
	} else {
		usage.CPUSeconds = float64(out.ElapsedMS) / 1000
	}
	r.Usage = usage

	parse(r, out, a.name, req.SHA256, f.Spec.Start)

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
		r.Out.Lyrics.Source = source
	}

	return r, nil
}

// original is the prepared file of the service spec from the original.
func original(ctx context.Context, req *providers.Request, s *Service) (*audio.File, string, error) {
	f, err := req.Prep.Get(ctx, s.spec)
	return f, "original", err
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

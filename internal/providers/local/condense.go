package local

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"strings"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	condense "github.com/angels-you/air/services/condense/client"
)

// CondenseConfig are the CONDENSE_* keys.
type CondenseConfig struct {
	ServiceConfig

	// MinDuration: a shorter track is not condensed, the service is not
	// asked (status skipped); 0: every track
	MinDuration time.Duration `env:"MIN_DURATION"`

	// the analysis of the service, 0: its own default
	BlockSeconds   float64 `env:"BLOCK_SECONDS"`    // length of the compared sequences, 5 to 15 seconds
	Threshold      float64 `env:"THRESHOLD"`        // similarity from which two sequences are a repeat, 0 to 1
	MinKeepSeconds float64 `env:"MIN_KEEP_SECONDS"` // the kept parts are never shorter than this in total

	// MaxSeconds is the longest condensed version a provider reads: the
	// best ranked parts within it; 0: every kept part
	MaxSeconds time.Duration `env:"MAX_SECONDS"`

	// Providers read the condensed version instead of the whole track;
	// every other provider reads what it read before
	Providers []string `env:"PROVIDERS"`
}

// CondenseReaders is the default of CONDENSE_PROVIDERS: the models that
// describe what the track sounds like. whisper reads the condensed
// version in the language mode only; clap, mert and muq read the whole
// track when they return the vector of every window (*_RETURN_SEGMENTS).
var CondenseReaders = []string{"clap", "mert", "muq", "musicnn", "panns", "whisper", "openai_audio", "gemini", "qwen", "qwen_local"}

// readers are the configured readers: lower case names, no empty one.
func (a CondenseConfig) readers() []string {
	out := make([]string, 0, len(a.Providers))
	for _, name := range a.Providers {
		if name = strings.ToLower(strings.TrimSpace(name)); name != "" {
			out = append(out, name)
		}
	}

	return out
}

// NewCondense is the condense service (services/condense): the parts of
// the 22050 Hz mono mix that repeat and the cut list of a version where
// each sounds once. It measures nothing of the report: its result is
// read by the providers of CONDENSE_PROVIDERS (providers.Condensed),
// which then listen to about half of the track. The service answers
// times only; the audio is cut from the original by the Preparer.
func NewCondense(cfg CondenseConfig) *Service {
	c := condense.New(cfg.URL)
	c.APIKey = cfg.APIKey
	if cfg.Timeout > 0 {
		c.HTTP.Timeout = cfg.Timeout
	}

	return &Service{
		name: providers.Condense, cfg: cfg.ServiceConfig, verified: true,
		caps: []models.Capability{models.CapabilityCondense},
		spec: audio.WAV22Mono,

		// a track too short for the service is nothing to condense either
		skips: []string{models.CodeTooShort},
		skip: func(req *providers.Request) *models.ProviderError {
			d := req.Duration()
			if d <= 0 || cfg.MinDuration <= 0 || d >= cfg.MinDuration.Seconds() {
				return nil
			}

			return models.NewError(models.CodeTooShort, fmt.Sprintf("the track is %.0f s, shorter than CONDENSE_MIN_DURATION (%s): not condensed", d, cfg.MinDuration), false, nil)
		},
		ping: func(ctx context.Context) error {
			_, err := c.Ready(ctx)
			return err
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			r, err := c.CondenseFile(ctx, f.Path, condense.Options{BlockSeconds: cfg.BlockSeconds, Threshold: cfg.Threshold, MinKeepSeconds: cfg.MinKeepSeconds})
			if err != nil {
				return nil, condenseFailure(ctx, err)
			}

			return condenseOutput(r, cfg), nil
		},
	}
}

// condenseFailure maps an error of the client to a provider error. The
// client checks the cut list itself: what is neither an error answer nor
// a transport error is an answer that cannot be used.
func condenseFailure(ctx context.Context, err error) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}

	var e *condense.APIError
	if errors.As(err, &e) {
		return Failure(e.StatusCode, e.Code, e.Message)
	}

	var u *url.Error
	if errors.As(err, &u) {
		return Failure(0, "", err.Error())
	}

	return models.NewError(models.CodeBadResponse, providers.Cut(err.Error(), 200), false, nil)
}

// condenseOutput maps the answer of the service: the cut list for the
// other providers, with who reads it, and its numbers for the report.
// The ratio is counted from the segments, not taken from the answer.
func condenseOutput(r *condense.Result, cfg CondenseConfig) *Output {
	cut := &models.CutList{
		Duration:   round3(r.Duration),
		Providers:  cfg.readers(),
		MaxSeconds: cfg.MaxSeconds.Seconds(),
	}

	seconds := 0.0
	segments := make([]any, 0, len(r.Segments))
	for _, s := range r.Segments {
		cut.Segments = append(cut.Segments, models.CutSegment{Start: s.Start, End: s.End, Group: s.Group, Rank: s.Rank, Repeats: s.Repeats, Covers: s.Covers})
		seconds += s.End - s.Start
		segments = append(segments, map[string]any{"start": s.Start, "end": s.End, "group": s.Group, "rank": s.Rank, "repeats": s.Repeats, "covers": s.Covers})
	}

	cut.Seconds = round3(seconds)
	if r.Duration > 0 {
		cut.Ratio = round3(seconds / r.Duration)
	}

	groups := make([]any, 0, len(r.Groups))
	for _, g := range r.Groups {
		members := make([]any, 0, len(g.Members))
		for _, m := range g.Members {
			members = append(members, map[string]any{"start": m.Start, "end": m.End})
		}

		groups = append(groups, map[string]any{"id": g.ID, "repeats": g.Repeats, "seconds": g.Seconds, "similarity": g.Similarity, "members": members})
	}

	model := r.Engine
	if model == "" {
		model = providers.Condense
	}

	duration := r.Duration
	used := cut.Ratio > 0 && cut.Ratio < providers.CondenseMaxRatio

	out := &Output{
		Model:        model,
		Version:      r.Version,
		ElapsedMS:    r.ElapsedMS,
		AudioSeconds: &duration,
		Cut:          cut,
		Features: map[string]any{
			"duration":          cut.Duration,
			"condensed_seconds": cut.Seconds,
			"ratio":             cut.Ratio,
			"segments":          len(r.Segments),
			"groups":            len(r.Groups),
			"used":              used, // false: the cut keeps nearly everything, the providers read the original
		},
		Data: map[string]any{
			"segments":      segments,
			"groups":        groups,
			"block_seconds": r.BlockSeconds,
			"threshold":     r.Threshold,
			"readers":       cut.Providers,
			"max_ratio":     providers.CondenseMaxRatio,
		},
		Warnings: append([]string(nil), r.Warnings...),
	}

	// the tempo the cuts are aligned to: of the service, not the bpm of the report
	if r.Tempo != nil {
		out.Features["tempo"] = *r.Tempo
	}
	if cut.MaxSeconds > 0 {
		out.Data["max_seconds"] = cut.MaxSeconds
	}

	return out
}

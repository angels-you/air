package local

import (
	"context"
	"errors"
	"math"
	"strings"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	librosa "github.com/angels-you/air/services/librosa/client"
)

// NewLibrosa is the librosa service (services/librosa): tempo, beats,
// key, spectral, timbre and rhythm descriptors of the 22050 Hz mono mix.
func NewLibrosa(cfg ServiceConfig) *Service {
	c := librosa.New(cfg.URL)
	c.APIKey = cfg.APIKey
	c.HTTP.Timeout = cfg.Timeout

	return &Service{
		name: "librosa", cfg: cfg, verified: true,
		caps: []models.Capability{models.CapabilityTempo, models.CapabilityHarmony},
		spec: audio.WAV22Mono,
		ping: func(ctx context.Context) error {
			_, err := c.Ready(ctx)
			return err
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			r, err := c.AnalyzeFile(ctx, f.Path)
			if err != nil {
				return nil, librosaFailure(ctx, err)
			}

			return librosaOutput(r), nil
		},
	}
}

// librosaFailure maps an error of the client to a provider error.
func librosaFailure(ctx context.Context, err error) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}

	var e *librosa.APIError
	if errors.As(err, &e) {
		return Failure(e.StatusCode, e.Code, e.Message)
	}

	return Failure(0, "", err.Error())
}

// librosaOutput maps the answer of the service. Unknown values (null)
// are left out, never 0; the beat list must be rising seconds.
func librosaOutput(r *librosa.Result) *Output {
	out := &Output{
		Model:        "librosa",
		Version:      r.Version,
		ElapsedMS:    r.ElapsedMS,
		AudioSeconds: r.AudioSeconds,
		Features:     map[string]any{},
		Data:         map[string]any{},
		Warnings:     r.Warnings,
	}

	for k, v := range r.Features {
		if v = librosaKnown(v); v != nil {
			out.Features[k] = v
		}
	}

	// a tempo is positive
	for _, k := range []string{"bpm", "bpm_tempogram", "bpm_default"} {
		if bpm, ok := num(out.Features[k]); !ok || bpm <= 0 {
			delete(out.Features, k)
		}
	}
	if _, ok := out.Features["bpm"]; !ok {
		delete(out.Features, "bpm_refined")
	}

	// the key is a tonic; the scale may be unknown (major and minor tie)
	key, _ := out.Features["key"].(string)
	scale, _ := out.Features["scale"].(string)
	if scale != "major" && scale != "minor" {
		delete(out.Features, "scale")
	}
	if key == "" {
		for _, k := range []string{"scale", "key_confidence", "key_margin", "key_method"} {
			delete(out.Features, k)
		}
	}

	for k, v := range r.Data {
		if v = librosaKnown(v); v != nil {
			out.Data[k] = v
		}
	}

	if beats, ok := r.Data["beats"].([]any); ok && len(beats) > 0 {
		if librosaRising(beats, r.AudioSeconds) {
			out.Data["beats"] = beats
		} else {
			delete(out.Data, "beats")
			delete(out.Features, "beats_count")
			out.Partial = true
			out.Warnings = append(out.Warnings, "librosa: beat times are not rising seconds inside the track, dropped")
		}
	}

	return out
}

// librosaKnown drops null, empty and non finite values; maps lose their unknown
// keys, lists are positional and stay as they are (null: unknown point).
func librosaKnown(v any) any {
	switch x := v.(type) {
	case nil:
		return nil
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil
		}
	case string:
		if strings.TrimSpace(x) == "" {
			return nil
		}
	case map[string]any:
		m := make(map[string]any, len(x))
		for k, item := range x {
			if item = librosaKnown(item); item != nil {
				m[k] = item
			}
		}

		if len(m) == 0 {
			return nil
		}

		return m
	case []any:
		if len(x) == 0 {
			return nil
		}
	}

	return v
}

// librosaRising reports a list of finite times, each after the one before, inside the track.
func librosaRising(list []any, seconds *float64) bool {
	last := -1.0
	for _, item := range list {
		t, ok := num(item)
		if !ok || t < 0 || t <= last || (seconds != nil && t > *seconds+0.05) {
			return false
		}

		last = t
	}

	return true
}

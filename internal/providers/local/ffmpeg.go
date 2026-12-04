// Package local holds the providers that run inside Music Angels
// infrastructure: ffmpeg and chromaprint in the AIR container, and the
// models of the air-models inference worker (librosa, CLAP, Demucs,
// faster-whisper and the phase 4 models) reached over a private network.
// No audio leaves the infrastructure.
package local

import (
	"context"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// FFmpegConfig are the FFMPEG_* keys.
type FFmpegConfig struct {
	Enabled bool          `env:"ENABLED"`
	Path    string        `env:"PATH"`
	Probe   string        `env:"PROBE_PATH"` // FFPROBE_PATH is read by the main config
	Timeout time.Duration `env:"TIMEOUT"`
}

// FFmpeg is the mandatory technical analysis.
type FFmpeg struct {
	cfg   FFmpegConfig
	tools *audio.Tools
}

// NewFFmpeg is the provider over tools.
func NewFFmpeg(cfg FFmpegConfig, tools *audio.Tools) *FFmpeg {
	return &FFmpeg{cfg: cfg, tools: tools}
}

// Name of the provider.
func (a *FFmpeg) Name() string { return providers.FFmpeg }

// Version of the adapter.
func (a *FFmpeg) Version() string { return "1.0.0" }

// Enabled always: the technical block is mandatory.
func (a *FFmpeg) Enabled() bool { return true }

// Capabilities of the provider.
func (a *FFmpeg) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityTechnical, models.CapabilityMetadata}
}

// Info of the provider.
func (a *FFmpeg) Info() providers.Info {
	return providers.Info{
		Kind:     models.KindLocal,
		Stage:    providers.StageAnalyze,
		Device:   "cpu",
		Verified: true,
		Required: true,
		Free:     true,
		Timeout:  a.cfg.Timeout,
	}
}

// Health runs the binaries.
func (a *FFmpeg) Health(ctx context.Context) error {
	return a.tools.Check(ctx)
}

// Analyze measures the original. Measurements Bee made of the same file
// (same sha256) are reused; technical=false keeps the probe only.
func (a *FFmpeg) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	r := providers.NewResult(a, models.StatusComplete)
	r.Model = "ffmpeg"
	r.AudioSeconds = providers.Seconds(req.Duration())

	var t *models.Technical
	bee := req.Job.Technical

	switch {
	case !req.Options.Technical:
		t = audio.Base(req.Probe)
		r.Warn("loudness, quality and silence not measured: options.technical is false")
	case bee != nil && bee.SHA256 != "" && bee.SHA256 == req.SHA256 && bee.Loudness != nil:
		t = audio.Base(req.Probe)
		t.Loudness, t.Quality, t.Silence, t.Dynamics = bee.Loudness, bee.Quality, bee.Silence, bee.Dynamics
		t.Source = "bee"
		r.Warn("loudness, quality and silence reused from bee (same sha256)")
	default:
		var err error
		t, err = a.tools.Measure(ctx, req.Original, req.Probe, req.Dir)
		if err != nil {
			return nil, err
		}
	}

	t.Size = req.Size
	t.SHA256 = req.SHA256

	r.Ensure().Technical = t
	r.Segments = []models.AnalyzedSegment{{Start: 0, End: req.Duration(), Label: "full"}}

	if l := t.Loudness; l != nil {
		r.Features = map[string]any{
			"integrated_lufs": l.IntegratedLUFS,
			"lra":             l.LRA,
			"true_peak_dbtp":  l.TruePeakDBTP,
		}
	}

	return r, nil
}

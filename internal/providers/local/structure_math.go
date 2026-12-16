package local

import (
	"context"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/services/structure"
	structuremath "github.com/angels-you/air/services/structure-math"
)

// StructureMath is the mandatory waveform analyzer.
type StructureMath struct {
	cfg structuremath.Config
}

// NewStructureMath creates a local analyzer without a model or audio input.
func NewStructureMath(cfg structuremath.Config) *StructureMath {
	return &StructureMath{cfg: cfg}
}

// Name identifies the source of the sections.
func (a *StructureMath) Name() string { return models.StructureMath }

// Version identifies the provider adapter.
func (a *StructureMath) Version() string { return "1.0.0" }

// Enabled keeps the waveform analyzer available in every profile.
func (a *StructureMath) Enabled() bool { return true }

// Capabilities lets the struct part wait for the final decision.
func (a *StructureMath) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityStructure}
}

// Info waits only for the FFmpeg envelope, independently of model inference.
func (a *StructureMath) Info() providers.Info {
	return providers.Info{
		Kind: models.KindLocal, Stage: providers.StageAnalyze, Device: "cpu",
		Required: true, Free: true, Verified: true, After: []string{providers.FFmpeg},
	}
}

// Analyze uses the supplied Bee peaks or the envelope from this job's
// measurement on every track. The aggregator chooses the published sections.
func (a *StructureMath) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	r := providers.NewResult(a, models.StatusComplete)
	// A duration from the wire can be arbitrarily large even for one
	// peak. Reject impossible reports before allocating their sections.
	const minSectionBytes = 64 // JSON field names, label and provider alone
	if req.Duration()/a.cfg.MaxDuration.Seconds() > models.MaxReportBytes/minSectionBytes {
		return nil, models.NewError(models.CodeTooLong, "required sections exceed the report size limit", false, nil)
	}
	res, err := a.cfg.Analyze(ctx, req.Duration(), a.envelope(req))
	if err != nil {
		return nil, models.NewError(models.CodeInvalidAudio, err.Error(), false, err)
	}
	r.Model, r.Version = res.Model, res.Version
	r.AudioSeconds = &res.Duration
	r.Data = map[string]any{"device": res.Device, "processing_ms": res.ProcessingMS}
	r.Features = map[string]any{"sections_count": len(res.Segments)}
	out := r.Ensure()
	out.Structure = make([]models.Section, len(res.Segments))
	for i, s := range res.Segments {
		out.Structure[i] = models.Section{Start: s.Start, End: s.End, Label: structure.Type(s.Label)}
	}
	return r, nil
}

// envelope prefers supplied peaks unless their file hash contradicts the probe.
func (a *StructureMath) envelope(req *providers.Request) []float64 {
	bee := req.Job.Technical
	match := bee == nil || bee.SHA256 == "" || req.SHA256 == "" || bee.SHA256 == req.SHA256
	if peaks := req.Job.Waveform; peaks != nil && match {
		wave := make([]float64, len(peaks))
		for i, v := range peaks {
			wave[i] = float64(v) / 255
		}
		return wave
	}
	if req.Results != nil {
		f := req.Results.Useful(providers.FFmpeg)
		if f != nil && f.Out != nil && f.Out.Technical != nil {
			return f.Out.Technical.Envelope
		}
	}
	return nil
}

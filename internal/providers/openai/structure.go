package openai

import (
	"context"
	"encoding/base64"
	"fmt"
	"time"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/services/structure"
	structuregpt "github.com/angels-you/air/services/structure-gpt"
)

// StructureConfig holds the independent STRUCTURE_GPT_* settings.
type StructureConfig struct {
	Enabled bool          `env:"ENABLED"`
	Model   string        `env:"MODEL"`
	Timeout time.Duration `env:"TIMEOUT"`
}

// Structure infers sections from a waveform without uploading audio.
type Structure struct {
	structured
	settings StructureConfig
}

// NewStructure uses the shared OpenAI credentials with a separate vision model.
func NewStructure(cfg Config, settings StructureConfig, prompt *Prompt, s *schema.Schema, observer providers.HTTPObserver) *Structure {
	return &Structure{
		structured: structured{cfg: cfg, model: settings.Model, client: cfg.client(models.StructureGPT, observer), prompt: prompt, schema: s},
		settings:   settings,
	}
}

// Name identifies the analyzer in plans and reports.
func (a *Structure) Name() string { return models.StructureGPT }

// Version identifies the adapter.
func (a *Structure) Version() string { return "1.0.0" }

// Enabled respects both the OpenAI and structure switches.
func (a *Structure) Enabled() bool { return a.cfg.Enabled && a.settings.Enabled }

// Check requires independent model selection and shared credentials.
func (a *Structure) Check() error { return a.cfg.check(a.model, "STRUCTURE_GPT_MODEL") }

// Capabilities makes the structure part wait for this analysis.
func (a *Structure) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityStructure}
}

// Info waits for both the waveform and SongFormer when planned.
func (a *Structure) Info() providers.Info {
	return providers.Info{Kind: models.KindAPI, Stage: providers.StageAnalyze, SendsData: true,
		After: []string{providers.FFmpeg, models.SongFormer}, Timeout: a.settings.Timeout}
}

const structureTokenLimit = 6000

// Estimate budgets for the fixed-size image, instructions, schema and output.
func (a *Structure) Estimate(*providers.Request) (string, *models.Usage) {
	return a.model, &models.Usage{InputTokens: 4096, OutputTokens: structureTokenLimit, Requests: 1}
}

// Analyze sends a single image with the track duration and checks full coverage.
func (a *Structure) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	wave, err := req.PrepareEnvelope(ctx)
	if err != nil {
		return nil, err
	}
	png, err := structuregpt.Waveform(wave)
	if err != nil || req.Duration() <= 0 {
		return nil, models.NewError(models.CodeInvalidAudio, "structure-gpt requires waveform and duration", false, err)
	}
	content := []inputContent{
		{Type: "input_text", Text: fmt.Sprintf("Track duration in seconds = %g", req.Duration())},
		{Type: "input_image", ImageURL: "data:image/png;base64," + base64.StdEncoding.EncodeToString(png), Detail: "high"},
	}
	var answer structure.Result
	r, err := a.requestContent(ctx, a, "track_structure", a.prompt.Text, content, structureTokenLimit, &answer)
	if err != nil || !r.Status.Useful() {
		return r, err
	}
	if err := structuregpt.Validate(&answer, req.Duration()); err != nil {
		return a.failed(r, models.CodeBadResponse, err.Error())
	}
	r.AudioSeconds = &answer.Duration
	r.Features = map[string]any{"sections_count": len(answer.Segments)}
	out := r.Ensure()
	for _, s := range answer.Segments {
		out.Structure = append(out.Structure, models.Section{Start: s.Start, End: s.End, Label: structure.Type(s.Label)})
	}
	return r, nil
}

// Package gemini describes the music with Google Gemini (generateContent
// with an inline audio clip and a JSON schema answer). Only a paid
// (billing enabled) key keeps prompts out of Google's product training;
// AIR does not check the key tier.
package gemini

import (
	"context"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/multimodal"
	"github.com/angels-you/air/models"
)

// Config are the GEMINI_* keys.
type Config struct {
	Enabled     bool          `env:"ENABLED"`
	APIKey      string        `env:"API_KEY"`
	Model       string        `env:"MODEL"`
	BaseURL     string        `env:"BASE_URL"`
	MaxDuration time.Duration `env:"MAX_DURATION"`
	Window      string        `env:"WINDOW"`
	Timeout     time.Duration `env:"TIMEOUT"`
	Insecure    bool          `env:"INSECURE"`
}

// Defaults of the specification.
func (a *Config) Defaults() {
	a.BaseURL = "https://generativelanguage.googleapis.com/v1beta"
	a.MaxDuration = 90 * time.Second
	a.Window = "middle"
	a.Timeout = 120 * time.Second
}

// spec of the clip: mono mp3.
var spec = audio.Spec{Codec: "mp3", Channels: 1, Bitrate: 128}

// Gemini is the provider.
type Gemini struct {
	cfg      Config
	client   *providers.Client
	kit      *multimodal.Kit
	language string
}

// New is the provider.
func New(cfg Config, kit *multimodal.Kit, language string, observer providers.HTTPObserver) *Gemini {
	c := providers.NewClient("gemini", 3, false, cfg.Insecure)
	c.Observer = observer

	return &Gemini{cfg: cfg, client: c, kit: kit, language: language}
}

// Name of the provider.
func (a *Gemini) Name() string { return "gemini" }

// Version of the adapter.
func (a *Gemini) Version() string { return "1.0.0" }

// Enabled by GEMINI_ENABLED.
func (a *Gemini) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *Gemini) Capabilities() []models.Capability {
	return []models.Capability{
		models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments,
		models.CapabilityVocals, models.CapabilityDescription, models.CapabilityLyrics,
	}
}

// Info: request shape from search summaries of the docs: unverified.
func (a *Gemini) Info() providers.Info {
	return providers.Info{
		Kind: models.KindAPI, Stage: providers.StageAnalyze, AfterAny: providers.StructureLocal,
		Audio: []audio.Spec{spec}, SendsAudio: true, Verified: false, Timeout: a.cfg.Timeout,
	}
}

// Check needs the key and the model.
func (a *Gemini) Check() error {
	if strings.TrimSpace(a.cfg.APIKey) == "" || strings.TrimSpace(a.cfg.Model) == "" {
		return models.NewError(models.CodeMissingCredentials, "GEMINI_API_KEY and GEMINI_MODEL are required", false, nil)
	}

	return nil
}

// Estimate is the clip time, the prompt and the output.
func (a *Gemini) Estimate(req *providers.Request) (string, *models.Usage) {
	sec := min(req.Duration(), a.cfg.MaxDuration.Seconds())
	return a.cfg.Model, &models.Usage{AudioSeconds: sec, InputTokens: int64(len(a.kit.Prompt)/3 + 300), OutputTokens: 2000, Requests: 1}
}

// answer of generateContent.
type answer struct {
	Candidates []struct {
		FinishReason string `json:"finishReason"`
		Content      struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"content"`
	} `json:"candidates"`
	PromptFeedback *struct {
		BlockReason string `json:"blockReason"`
	} `json:"promptFeedback"`
	UsageMetadata *struct {
		PromptTokenCount     int64 `json:"promptTokenCount"`
		CandidatesTokenCount int64 `json:"candidatesTokenCount"`
		ThoughtsTokenCount   int64 `json:"thoughtsTokenCount"`
		PromptTokensDetails  []struct {
			Modality   string `json:"modality"`
			TokenCount int64  `json:"tokenCount"`
		} `json:"promptTokensDetails"`
	} `json:"usageMetadata"`
	ModelVersion string `json:"modelVersion"`
}

// Analyze sends the clip inline.
func (a *Gemini) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	f, err := multimodal.Clip(ctx, req, a.cfg.MaxDuration, a.cfg.Window, spec)
	if err != nil {
		return nil, err
	}

	data, err := multimodal.Base64(f.Path)
	if err != nil {
		return nil, err
	}

	language := req.Language
	if language == "" {
		language = a.language
	}

	body := map[string]any{
		"systemInstruction": map[string]any{"parts": []any{map[string]any{"text": a.kit.Instructions(language)}}},
		"contents": []any{map[string]any{
			"role": "user",
			"parts": []any{
				map[string]any{"text": multimodal.UserText(req.Job)},
				map[string]any{"inlineData": map[string]any{"mimeType": "audio/mp3", "data": data}},
			},
		}},
		"generationConfig": map[string]any{
			"responseMimeType":   "application/json",
			"responseJsonSchema": a.kit.Schema.Raw(),
			"maxOutputTokens":    2000,
		},
	}

	u := strings.TrimRight(a.cfg.BaseURL, "/") + "/models/" + url.PathEscape(a.cfg.Model) + ":generateContent"
	resp, perr := a.client.Do(ctx, providers.Call{
		Build: providers.JSONRequest(http.MethodPost, u, body, map[string]string{"x-goog-api-key": a.cfg.APIKey}),
	})
	if perr != nil {
		return nil, perr
	}

	var out answer
	if perr := providers.Decode(resp.Body, &out); perr != nil {
		return nil, perr
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = a.cfg.Model
	r.Version = out.ModelVersion
	r.AudioSeconds = providers.Seconds(f.Duration)
	r.Segments = []models.AnalyzedSegment{{Start: f.Spec.Start, End: f.Spec.Start + f.Duration, Label: "clip"}}

	if m := out.UsageMetadata; m != nil {
		u := &models.Usage{InputTokens: m.PromptTokenCount, OutputTokens: m.CandidatesTokenCount + m.ThoughtsTokenCount, AudioSeconds: f.Duration, Requests: 1}
		for _, d := range m.PromptTokensDetails {
			if d.Modality == "AUDIO" {
				u.AudioInputTokens = d.TokenCount
			}
		}
		r.Usage = u
	}

	if out.PromptFeedback != nil && out.PromptFeedback.BlockReason != "" {
		r.Status, r.Error = models.StatusFailed, models.NewError(models.CodeRefusal, "blocked: "+out.PromptFeedback.BlockReason, false, nil)
		return r, nil
	}

	if len(out.Candidates) == 0 {
		return nil, models.NewError(models.CodeBadResponse, "no candidate", false, nil)
	}

	c := out.Candidates[0]
	if c.FinishReason != "" && c.FinishReason != "STOP" {
		r.Status, r.Error = models.StatusFailed, models.NewError(models.CodeIncomplete, "finish reason "+c.FinishReason, false, nil)
		return r, nil
	}

	var text strings.Builder
	for _, p := range c.Content.Parts {
		text.WriteString(p.Text)
	}

	if perr := a.kit.Parse(text.String(), r); perr != nil {
		r.Status, r.Error = models.StatusFailed, perr
	}

	return r, nil
}

package openai

import (
	"context"
	"net/http"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/multimodal"
	"github.com/angels-you/air/models"
)

// audioSpec is the clip: mono mp3 128 kbit/s (Chat Completions takes
// wav or mp3 only).
var audioSpec = audio.Spec{Codec: "mp3", Channels: 1, Bitrate: 128}

// Audio is openai_audio: a clip of the track to an audio model through
// Chat Completions (input_audio). The Responses api takes no audio. The
// answer is validated against schemas/audio_analysis.json by AIR:
// structured outputs are not documented for audio models, so none is
// asked. Never used for measurements.
type Audio struct {
	cfg      Config
	client   *providers.Client
	kit      *multimodal.Kit
	language string
}

// NewAudio is the provider.
func NewAudio(cfg Config, kit *multimodal.Kit, language string, observer providers.HTTPObserver) *Audio {
	return &Audio{cfg: cfg, client: cfg.client("openai_audio", observer), kit: kit, language: language}
}

// Name of the provider.
func (a *Audio) Name() string { return "openai_audio" }

// Version of the adapter.
func (a *Audio) Version() string { return "1.0.0" }

// Enabled by OPENAI_ENABLED and OPENAI_AUDIO_ENABLED.
func (a *Audio) Enabled() bool { return a.cfg.Enabled && a.cfg.AudioEnabled }

// Capabilities of the provider.
func (a *Audio) Capabilities() []models.Capability {
	return []models.Capability{
		models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments,
		models.CapabilityVocals, models.CapabilityDescription, models.CapabilityLyrics,
	}
}

// Info of the provider.
func (a *Audio) Info() providers.Info {
	return providers.Info{
		Kind:       models.KindAPI,
		Stage:      providers.StageAnalyze,
		After:      []string{providers.Condense}, // the condensed clip when there is one
		AfterAny:   providers.StructureLocal,     // the chorus window when known
		Audio:      []audio.Spec{audioSpec},
		SendsAudio: true,
		Verified:   true,
		Timeout:    a.cfg.AudioTimeout,
	}
}

// Check needs the key and the model.
func (a *Audio) Check() error {
	return a.cfg.check(a.cfg.AudioModel, "OPENAI_AUDIO_MODEL")
}

// Estimate is the clip time, the prompt and up to 2000 output tokens;
// the audio tokens are priced by pricing.json (audio_tokens_per_second).
func (a *Audio) Estimate(req *providers.Request) (string, *models.Usage) {
	sec := min(req.Duration(), a.cfg.AudioMaxDuration.Seconds())
	return a.cfg.AudioModel, &models.Usage{AudioSeconds: sec, InputTokens: int64(len(a.kit.Prompt)/3 + 300), OutputTokens: 2000, Requests: 1}
}

// chatRequest is POST /v1/chat/completions.
type chatRequest struct {
	Model               string        `json:"model"`
	Modalities          []string      `json:"modalities"`
	Messages            []chatMessage `json:"messages"`
	MaxCompletionTokens int           `json:"max_completion_tokens"`
	Store               bool          `json:"store"`
}

// chatMessage is one message.
type chatMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

// chatPart is one content part of a user message.
type chatPart struct {
	Type       string      `json:"type"`
	Text       string      `json:"text,omitempty"`
	InputAudio *inputAudio `json:"input_audio,omitempty"`
}

// inputAudio is the base64 clip.
type inputAudio struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}

// chatResponse is the answer.
type chatResponse struct {
	Model   string `json:"model"`
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Content *string `json:"content"`
			Refusal *string `json:"refusal"`
		} `json:"message"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens        int64 `json:"prompt_tokens"`
		CompletionTokens    int64 `json:"completion_tokens"`
		PromptTokensDetails struct {
			AudioTokens  int64 `json:"audio_tokens"`
			CachedTokens int64 `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
}

// Analyze sends the clip.
func (a *Audio) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	f, err := multimodal.Clip(ctx, req, a.Name(), a.cfg.AudioMaxDuration, a.cfg.AudioWindow, audioSpec)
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

	body := chatRequest{
		Model:      a.cfg.AudioModel,
		Modalities: []string{"text"},
		Messages: []chatMessage{
			{Role: "system", Content: a.kit.Instructions(language)},
			{Role: "user", Content: []chatPart{
				{Type: "text", Text: multimodal.UserText(req.Job)},
				{Type: "input_audio", InputAudio: &inputAudio{Data: data, Format: "mp3"}},
			}},
		},
		MaxCompletionTokens: 2000,
		Store:               false,
	}

	call := providers.Call{
		Build:    providers.JSONRequest(http.MethodPost, a.cfg.endpoint("/chat/completions"), body, a.cfg.headers()),
		Classify: classify,
	}

	resp, perr := a.client.Do(ctx, call)
	if perr != nil {
		return nil, perr
	}

	var out chatResponse
	if perr := providers.Decode(resp.Body, &out); perr != nil {
		return nil, perr
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = out.Model
	if r.Model == "" {
		r.Model = a.cfg.AudioModel
	}
	r.Version = r.Model
	r.AudioSeconds = providers.Seconds(f.Duration)
	r.Segments = f.Analyzed("clip")

	if out.Usage != nil {
		r.Usage = &models.Usage{
			InputTokens:      out.Usage.PromptTokens,
			OutputTokens:     out.Usage.CompletionTokens,
			AudioInputTokens: out.Usage.PromptTokensDetails.AudioTokens,
			CachedTokens:     out.Usage.PromptTokensDetails.CachedTokens,
			AudioSeconds:     f.Duration,
			Requests:         1,
		}
	}

	if len(out.Choices) == 0 {
		return nil, models.NewError(models.CodeBadResponse, "the answer has no choice", false, nil)
	}

	msg := out.Choices[0].Message
	switch {
	case msg.Refusal != nil && *msg.Refusal != "":
		r.Status, r.Error = models.StatusFailed, models.NewError(models.CodeRefusal, "the model refused: "+providers.Cut(*msg.Refusal, 300), false, nil)
		return r, nil
	case out.Choices[0].FinishReason == "length":
		r.Status, r.Error = models.StatusFailed, models.NewError(models.CodeIncomplete, "the answer was cut by the token limit", false, nil)
		return r, nil
	case msg.Content == nil:
		return nil, models.NewError(models.CodeBadResponse, "the answer has no content", false, nil)
	}

	if perr := a.kit.Parse(*msg.Content, r); perr != nil {
		r.Status, r.Error = models.StatusFailed, perr
	}

	return r, nil
}

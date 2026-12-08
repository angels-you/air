// Package qwen describes the music with Qwen Omni through an OpenAI
// compatible chat completions endpoint with input_audio: the Alibaba
// Cloud Model Studio api (qwen, audio leaves, streaming required) or a
// local inference container (qwen_local, private network, no audio
// leaves).
package qwen

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/multimodal"
	"github.com/angels-you/air/models"
)

// Config are the QWEN_* or QWEN_LOCAL_* keys.
type Config struct {
	Enabled     bool          `env:"ENABLED"`
	APIKey      string        `env:"API_KEY"`
	BaseURL     string        `env:"BASE_URL"` // cloud: .../compatible-mode/v1
	URL         string        `env:"URL"`      // local: http://qwen:8080
	Model       string        `env:"MODEL"`
	MaxDuration time.Duration `env:"MAX_DURATION"`
	Stream      bool          `env:"STREAM"`
	Timeout     time.Duration `env:"TIMEOUT"`
	Insecure    bool          `env:"INSECURE"`
}

// Defaults of the cloud api.
func (a *Config) Defaults() {
	a.MaxDuration = 60 * time.Second
	a.Stream = true
	a.Timeout = 180 * time.Second
}

// LocalDefaults of the local container.
func (a *Config) LocalDefaults() {
	a.URL = "http://qwen:8080"
	a.MaxDuration = 60 * time.Second
	a.Stream = false
	a.Timeout = 300 * time.Second
}

// spec of the clip: mono mp3 (base64 under the 10 MB limit).
var spec = audio.Spec{Codec: "mp3", Channels: 1, Bitrate: 96}

// Qwen is the provider in one of both modes.
type Qwen struct {
	name     string
	local    bool
	cfg      Config
	client   *providers.Client
	kit      *multimodal.Kit
	language string
}

// New is the cloud provider (qwen).
func New(cfg Config, kit *multimodal.Kit, language string, observer providers.HTTPObserver) *Qwen {
	c := providers.NewClient("qwen", 2, false, cfg.Insecure)
	c.Observer = observer

	return &Qwen{name: "qwen", cfg: cfg, client: c, kit: kit, language: language}
}

// NewLocal is the local container provider (qwen_local).
func NewLocal(cfg Config, kit *multimodal.Kit, language string, observer providers.HTTPObserver) *Qwen {
	c := providers.NewClient("qwen_local", 2, !cfg.Insecure, cfg.Insecure)
	c.Observer = observer

	return &Qwen{name: "qwen_local", local: true, cfg: cfg, client: c, kit: kit, language: language}
}

// Name of the provider.
func (a *Qwen) Name() string { return a.name }

// Version of the adapter.
func (a *Qwen) Version() string { return "1.0.0" }

// Enabled by QWEN_ENABLED or QWEN_LOCAL_ENABLED.
func (a *Qwen) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *Qwen) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments, models.CapabilityVocals, models.CapabilityDescription}
}

// Info: hybrid; the cloud request shape is from search summaries of the
// docs, the local endpoint depends on the inference server: unverified.
func (a *Qwen) Info() providers.Info {
	i := providers.Info{
		Kind: models.KindHybrid, Stage: providers.StageAnalyze, AfterAny: providers.StructureLocal,
		Audio: []audio.Spec{spec}, Verified: false, Timeout: a.cfg.Timeout,
	}

	if a.local {
		i.Kind, i.Device, i.Free = models.KindLocal, "gpu", true
	} else {
		i.Kind, i.SendsAudio = models.KindAPI, true
	}

	return i
}

// Check needs the endpoint, the model and, for the cloud, the key.
func (a *Qwen) Check() error {
	switch {
	case strings.TrimSpace(a.cfg.Model) == "":
		return models.NewError(models.CodeMissingCredentials, strings.ToUpper(a.name)+"_MODEL is not set", false, nil)
	case a.local && a.cfg.URL == "":
		return models.NewError(models.CodeMissingCredentials, "QWEN_LOCAL_URL is not set", false, nil)
	case !a.local && (a.cfg.APIKey == "" || a.cfg.BaseURL == ""):
		return models.NewError(models.CodeMissingCredentials, "QWEN_API_KEY and QWEN_BASE_URL are required", false, nil)
	}

	return nil
}

// Estimate is the clip, the prompt and the output.
func (a *Qwen) Estimate(req *providers.Request) (string, *models.Usage) {
	sec := min(req.Duration(), a.cfg.MaxDuration.Seconds())
	return a.cfg.Model, &models.Usage{AudioSeconds: sec, InputTokens: int64(len(a.kit.Prompt)/3 + 300), OutputTokens: 2000, Requests: 1}
}

// endpoint of chat completions.
func (a *Qwen) endpoint() string {
	if a.local {
		return strings.TrimRight(a.cfg.URL, "/") + "/v1/chat/completions"
	}

	return strings.TrimRight(a.cfg.BaseURL, "/") + "/chat/completions"
}

// usage of a chunk or an answer.
type usage struct {
	PromptTokens        int64 `json:"prompt_tokens"`
	CompletionTokens    int64 `json:"completion_tokens"`
	PromptTokensDetails struct {
		AudioTokens int64 `json:"audio_tokens"`
	} `json:"prompt_tokens_details"`
}

// chunk is a streamed or a whole answer.
type chunk struct {
	Model   string `json:"model"`
	Choices []struct {
		FinishReason *string `json:"finish_reason"`
		Delta        struct {
			Content string `json:"content"`
		} `json:"delta"`
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage *usage `json:"usage"`
}

// Analyze sends the clip.
func (a *Qwen) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	f, err := multimodal.Clip(ctx, req, a.cfg.MaxDuration, "middle", spec)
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
		"model":      a.cfg.Model,
		"modalities": []string{"text"},
		"messages": []any{
			map[string]any{"role": "system", "content": a.kit.Instructions(language)},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": "data:;base64," + data, "format": "mp3"}},
				map[string]any{"type": "text", "text": multimodal.UserText(req.Job)},
			}},
		},
		"stream": a.cfg.Stream,
	}
	if a.cfg.Stream {
		body["stream_options"] = map[string]any{"include_usage": true}
	}

	headers := map[string]string{}
	if a.cfg.APIKey != "" {
		headers["Authorization"] = "Bearer " + a.cfg.APIKey
	}

	resp, perr := a.client.Do(ctx, providers.Call{
		Build: providers.JSONRequest(http.MethodPost, a.endpoint(), body, headers),
		Safe:  a.local,
	})
	if perr != nil {
		return nil, perr
	}

	text, model, u, finish := a.read(resp.Body)

	r := providers.NewResult(a, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = model
	if r.Model == "" {
		r.Model = a.cfg.Model
	}
	r.AudioSeconds = providers.Seconds(f.Duration)
	r.Segments = []models.AnalyzedSegment{{Start: f.Spec.Start, End: f.Spec.Start + f.Duration, Label: "clip"}}

	if u != nil {
		r.Usage = &models.Usage{InputTokens: u.PromptTokens, OutputTokens: u.CompletionTokens, AudioInputTokens: u.PromptTokensDetails.AudioTokens, AudioSeconds: f.Duration, Requests: 1}
	} else if a.local {
		r.Usage = &models.Usage{AudioSeconds: f.Duration, Requests: 1}
	}

	if finish == "length" {
		r.Status, r.Error = models.StatusFailed, models.NewError(models.CodeIncomplete, "the answer was cut by the token limit", false, nil)
		return r, nil
	}

	if perr := a.kit.Parse(text, r); perr != nil {
		r.Status, r.Error = models.StatusFailed, perr
	}

	return r, nil
}

// read joins a streamed (server-sent events) or a whole answer.
func (a *Qwen) read(body []byte) (text, model string, u *usage, finish string) {
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) > 0 && trimmed[0] == '{' {
		var c chunk
		if json.Unmarshal(trimmed, &c) == nil {
			if len(c.Choices) > 0 {
				text = c.Choices[0].Message.Content
				if c.Choices[0].FinishReason != nil {
					finish = *c.Choices[0].FinishReason
				}
			}
			return text, c.Model, c.Usage, finish
		}
	}

	var b strings.Builder
	sc := bufio.NewScanner(bytes.NewReader(body))
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}

		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			break
		}

		var c chunk
		if json.Unmarshal([]byte(payload), &c) != nil {
			continue
		}

		if c.Model != "" {
			model = c.Model
		}
		if c.Usage != nil {
			u = c.Usage
		}
		for _, ch := range c.Choices {
			b.WriteString(ch.Delta.Content)
			if ch.FinishReason != nil && *ch.FinishReason != "" {
				finish = *ch.FinishReason
			}
		}
	}

	return b.String(), model, u, finish
}

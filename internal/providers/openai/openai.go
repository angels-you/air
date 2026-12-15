// Package openai holds the OpenAI providers: openai_summary (Responses
// API with Structured Outputs, the report), openai_lyrics (song candidates
// from transcribed lyrics), openai_embeddings (text
// embeddings of the report), openai_transcribe (Audio Transcriptions) and
// openai_audio (audio input analysis). No model version is fixed in the
// code: every model comes from the environment.
//
// Every request sets store=false where the API has it: responses are not
// kept for later retrieval.
package openai

import (
	"errors"
	"net/url"
	"strings"
	"time"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// Config are the OPENAI_* keys.
type Config struct {
	Enabled      bool   `env:"ENABLED"` // master switch and the summary
	APIKey       string `env:"API_KEY"`
	BaseURL      string `env:"BASE_URL"`
	Organization string `env:"ORGANIZATION"`
	Project      string `env:"PROJECT"`

	SummaryModel           string        `env:"SUMMARY_MODEL"`
	SummaryMaxOutputTokens int           `env:"SUMMARY_MAX_OUTPUT_TOKENS"`
	SummaryTimeout         time.Duration `env:"SUMMARY_TIMEOUT"`
	SummaryMaxInputTokens  int           `env:"SUMMARY_MAX_INPUT_TOKENS"` // the reservation of the input

	LyricsEnabled bool `env:"LYRICS_ENABLED"`

	AudioEnabled     bool          `env:"AUDIO_ENABLED"`
	AudioModel       string        `env:"AUDIO_MODEL"`
	AudioMaxDuration time.Duration `env:"AUDIO_MAX_DURATION"`
	AudioTimeout     time.Duration `env:"AUDIO_TIMEOUT"`
	AudioWindow      string        `env:"AUDIO_WINDOW"` // middle, chorus, start, end

	TranscribeEnabled bool          `env:"TRANSCRIBE_ENABLED"`
	TranscribeModel   string        `env:"TRANSCRIBE_MODEL"`
	TranscribeTimeout time.Duration `env:"TRANSCRIBE_TIMEOUT"`
	TranscribeVocals  bool          `env:"TRANSCRIBE_VOCALS"` // the vocals stem when demucs ran

	EmbeddingsEnabled    bool          `env:"EMBEDDINGS_ENABLED"`
	EmbeddingsModel      string        `env:"EMBEDDINGS_MODEL"`
	EmbeddingsDimensions int           `env:"EMBEDDINGS_DIMENSIONS"`
	EmbeddingsTimeout    time.Duration `env:"EMBEDDINGS_TIMEOUT"`

	RPM         int  `env:"RPM"`
	Concurrency int  `env:"CONCURRENCY"`
	Attempts    int  `env:"ATTEMPTS"`
	Insecure    bool `env:"INSECURE"` // mock servers on private addresses: tests only
}

// Defaults of the specification.
func (a *Config) Defaults() {
	a.Enabled = true
	a.BaseURL = "https://api.openai.com/v1"
	a.SummaryMaxOutputTokens = 6000
	a.SummaryTimeout = 120 * time.Second
	a.SummaryMaxInputTokens = 16000

	a.LyricsEnabled = true
	a.AudioEnabled = false
	a.AudioMaxDuration = 90 * time.Second
	a.AudioTimeout = 120 * time.Second
	a.AudioWindow = "middle"

	a.TranscribeEnabled = false
	a.TranscribeModel = "gpt-transcribe"
	a.TranscribeTimeout = 300 * time.Second
	a.TranscribeVocals = true

	// off: the report is published in parts and the vectors part holds the
	// audio embeddings only, so text embeddings would be paid for nothing
	a.EmbeddingsEnabled = false
	a.EmbeddingsModel = "text-embedding-3-small"
	a.EmbeddingsDimensions = 1536
	a.EmbeddingsTimeout = 60 * time.Second

	a.Concurrency = 8
	a.Attempts = 3
}

// Validate checks the keys of the enabled providers; the api key is not
// required here: a missing key makes the providers unavailable.
func (a *Config) Validate() (errs []error) {
	if !a.Enabled {
		return nil
	}

	u, err := url.Parse(a.BaseURL)
	if err != nil || u.Host == "" || (u.Scheme != "https" && !a.Insecure) {
		errs = append(errs, errors.New("config: OPENAI_BASE_URL must be an https url"))
	}

	if a.SummaryMaxOutputTokens < 256 {
		errs = append(errs, errors.New("config: OPENAI_SUMMARY_MAX_OUTPUT_TOKENS must be at least 256"))
	}

	if a.SummaryTimeout <= 0 {
		errs = append(errs, errors.New("config: OPENAI_SUMMARY_TIMEOUT must be positive"))
	}

	if a.AudioEnabled && a.AudioMaxDuration < 5*time.Second {
		errs = append(errs, errors.New("config: OPENAI_AUDIO_MAX_DURATION must be at least 5s"))
	}

	if a.EmbeddingsEnabled && a.EmbeddingsDimensions < 0 {
		errs = append(errs, errors.New("config: OPENAI_EMBEDDINGS_DIMENSIONS must not be negative"))
	}

	return
}

// client is the http client shared by the OpenAI providers.
func (a *Config) client(provider string, observer providers.HTTPObserver) *providers.Client {
	c := providers.NewClient(provider, a.Attempts, false, a.Insecure)
	c.Limiter = &providers.Limiter{PerMinute: a.RPM, Concurrent: a.Concurrency}
	c.Observer = observer

	return c
}

// headers of every request: never logged.
func (a *Config) headers() map[string]string {
	h := map[string]string{"Authorization": "Bearer " + a.APIKey}
	if a.Organization != "" {
		h["OpenAI-Organization"] = a.Organization
	}
	if a.Project != "" {
		h["OpenAI-Project"] = a.Project
	}

	return h
}

// endpoint is the url of a path.
func (a *Config) endpoint(path string) string {
	return strings.TrimRight(a.BaseURL, "/") + path
}

// check is the common credentials check.
func (a *Config) check(model, modelKey string) error {
	switch {
	case strings.TrimSpace(a.APIKey) == "":
		return models.NewError(models.CodeMissingCredentials, "OPENAI_API_KEY is not set", false, nil)
	case strings.TrimSpace(model) == "":
		return models.NewError(models.CodeMissingCredentials, modelKey+" is not set", false, nil)
	}

	return nil
}

// apiError is the error body of the OpenAI api.
type apiError struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    any    `json:"code"`
	} `json:"error"`
}

// classify maps an OpenAI error answer.
func classify(status int, body []byte) *models.ProviderError {
	e := providers.Status(status, body)

	var ae apiError
	if providers.Decode(body, &ae) == nil && ae.Error.Message != "" {
		e.Message += ": " + providers.Cut(ae.Error.Message, 300)

		code, _ := ae.Error.Code.(string)
		if code == "insufficient_quota" {
			e.Code = models.CodeInsufficientCredits
			e.Retryable = false
		}
	}

	return e
}

package openai

import (
	"context"
	"encoding/json"
	"strings"

	"github.com/angels-you/air/internal/aggregate"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
)

// Lyrics identifies possible songs independently of audio matches and tags.
type Lyrics struct {
	structured
}

// NewLyrics uses the summary model with its own prompt, schema and usage.
func NewLyrics(cfg Config, prompt *Prompt, s *schema.Schema, observer providers.HTTPObserver) *Lyrics {
	return &Lyrics{structured: structured{
		cfg: cfg, model: cfg.SummaryModel, client: cfg.client("openai_lyrics", observer), prompt: prompt, schema: s,
	}}
}

// Name identifies the provider in plans and results.
func (a *Lyrics) Name() string { return "openai_lyrics" }

// Version identifies the adapter.
func (a *Lyrics) Version() string { return "1.0.0" }

// Enabled checks both OpenAI switches.
func (a *Lyrics) Enabled() bool { return a.cfg.Enabled && a.cfg.LyricsEnabled }

// Check requires the configured Responses model and credentials.
func (a *Lyrics) Check() error {
	return a.cfg.check(a.cfg.SummaryModel, "OPENAI_SUMMARY_MODEL")
}

// Capabilities makes the fingerprint part wait for these candidates.
func (a *Lyrics) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityRecognition}
}

// Info waits for every planned transcription before selecting the lyrics.
func (a *Lyrics) Info() providers.Info {
	return providers.Info{
		Kind: models.KindAPI, Stage: providers.StageAnalyze, AfterCapability: models.CapabilityLyrics,
		SendsData: true, Timeout: a.cfg.SummaryTimeout,
	}
}

// limit bounds the short list of artist and title pairs.
func (a *Lyrics) limit() int { return min(a.cfg.SummaryMaxOutputTokens, 2048) }

// Estimate reserves at most one token per input byte, including the schema.
func (a *Lyrics) Estimate(req *providers.Request) (string, *models.Usage) {
	raw, _ := json.Marshal(a.schema.Raw())
	n := len(raw) + len(a.prompt.Text) + len(aggregate.LyricsText(req.Results.All()))
	return a.cfg.SummaryModel, &models.Usage{InputTokens: int64(n), OutputTokens: int64(a.limit()), Requests: 1}
}

// Analyze sends only the selected words. The provider and evidence type
// are assigned locally so a prediction cannot supply catalog identifiers.
func (a *Lyrics) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	text := aggregate.LyricsText(req.Results.All())
	if !req.Options.Lyrics || text == "" {
		return providers.Skip(a, models.StatusSkipped, models.CodeNoInput, "no transcribed lyrics"), nil
	}

	var answer struct {
		Recognition []struct {
			Artist string `json:"artist"`
			Title  string `json:"title"`
		} `json:"recognition"`
	}
	r, err := a.request(ctx, a, "lyrics_recognition", a.prompt.Text, text, a.limit(), &answer)
	if err != nil || !r.Status.Useful() {
		return r, err
	}

	out := r.Ensure()
	seen := map[[2]string]bool{}
	for _, song := range answer.Recognition {
		artist, title := strings.TrimSpace(song.Artist), strings.TrimSpace(song.Title)
		key := [2]string{strings.ToLower(artist), strings.ToLower(title)}
		if artist == "" || title == "" || seen[key] {
			continue
		}
		seen[key] = true
		out.Recognition = append(out.Recognition, &models.Recognition{
			Artist: artist, Title: title, Matched: true, Provider: a.Name(), Method: models.MethodLyricsInference,
		})
	}
	return r, nil
}

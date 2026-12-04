package openai

import (
	"context"
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/angels-you/air/internal/aggregate"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// Embeddings is openai_embeddings: independent text embeddings of the
// description, the lyrics, the mood and the search text of the report.
// They never replace audio embeddings.
type Embeddings struct {
	cfg    Config
	client *providers.Client
	agg    aggregate.Options
}

// NewEmbeddings is the provider.
func NewEmbeddings(cfg Config, agg aggregate.Options, observer providers.HTTPObserver) *Embeddings {
	return &Embeddings{cfg: cfg, client: cfg.client(providers.OpenAIEmbeddings, observer), agg: agg}
}

// Name of the provider.
func (a *Embeddings) Name() string { return providers.OpenAIEmbeddings }

// Version of the adapter.
func (a *Embeddings) Version() string { return "1.0.0" }

// Enabled by OPENAI_ENABLED and OPENAI_EMBEDDINGS_ENABLED.
func (a *Embeddings) Enabled() bool { return a.cfg.Enabled && a.cfg.EmbeddingsEnabled }

// Capabilities of the provider.
func (a *Embeddings) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityTextEmbedding}
}

// Info of the provider.
func (a *Embeddings) Info() providers.Info {
	return providers.Info{
		Kind:      models.KindAPI,
		Stage:     providers.StageEmbed,
		After:     []string{providers.OpenAISummary},
		SendsData: true,
		Verified:  true,
		Timeout:   a.cfg.EmbeddingsTimeout,
	}
}

// Check needs the key and the model.
func (a *Embeddings) Check() error {
	return a.cfg.check(a.cfg.EmbeddingsModel, "OPENAI_EMBEDDINGS_MODEL")
}

// text is one input of the request.
type text struct {
	kind string
	text string
}

// texts are the inputs from the summary and the lyrics.
func (a *Embeddings) texts(req *providers.Request) []text {
	var out []text

	if r := req.Results.Useful(providers.OpenAISummary); r != nil && r.Out != nil && r.Out.Summary != nil {
		s := r.Out.Summary

		desc := strings.TrimSpace(strings.Join([]string{s.Description.Long, s.Description.Production}, "\n"))
		if desc == "" {
			desc = s.Description.Medium
		}
		if desc != "" {
			out = append(out, text{models.EmbeddingDescription, desc})
		}

		mood := strings.Join(append(append(append([]string{}, s.Moods...), s.Emotions...), s.Textures...), ", ")
		if s.Description.Vibe != "" {
			mood = strings.TrimSpace(s.Description.Vibe + "\n" + mood)
		}
		if mood != "" {
			out = append(out, text{models.EmbeddingMood, mood})
		}

		if s.SearchText != "" {
			out = append(out, text{models.EmbeddingSearch, s.SearchText})
		}
	}

	if req.Options.Lyrics {
		o := a.agg
		o.WantLyrics = true
		rep := aggregate.Build(req.Job, req.Results.All(), nil, o)
		if rep.Lyrics != nil && strings.TrimSpace(rep.Lyrics.Text) != "" {
			out = append(out, text{models.EmbeddingLyrics, cutRunes(rep.Lyrics.Text, 24000)})
		}
	}

	return out
}

// Estimate counts the tokens of the inputs (3 characters a token: an
// upper bound for english).
func (a *Embeddings) Estimate(req *providers.Request) (string, *models.Usage) {
	n := 0
	for _, t := range a.texts(req) {
		n += len(t.text)/3 + 1
	}

	return a.cfg.EmbeddingsModel, &models.Usage{InputTokens: int64(n), Requests: 1}
}

// embeddingRequest is POST /v1/embeddings.
type embeddingRequest struct {
	Model          string   `json:"model"`
	Input          []string `json:"input"`
	Dimensions     int      `json:"dimensions,omitempty"`
	EncodingFormat string   `json:"encoding_format"`
}

// embeddingResponse is its answer.
type embeddingResponse struct {
	Model string `json:"model"`
	Data  []struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
	Usage struct {
		PromptTokens int64 `json:"prompt_tokens"`
	} `json:"usage"`
}

// Analyze embeds every text in one request.
func (a *Embeddings) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	texts := a.texts(req)
	if len(texts) == 0 {
		return providers.Skip(a, models.StatusSkipped, models.CodeNoInput, "no summary or lyrics to embed"), nil
	}

	body := embeddingRequest{Model: a.cfg.EmbeddingsModel, EncodingFormat: "float"}
	if strings.HasPrefix(a.cfg.EmbeddingsModel, "text-embedding-3") && a.cfg.EmbeddingsDimensions > 0 {
		body.Dimensions = a.cfg.EmbeddingsDimensions
	}
	for _, t := range texts {
		body.Input = append(body.Input, t.text)
	}

	call := providers.Call{
		Build:    providers.JSONRequest(http.MethodPost, a.cfg.endpoint("/embeddings"), body, a.cfg.headers()),
		Safe:     true, // cheap and without side effects: a repeat costs only tokens
		Classify: classify,
	}

	resp, perr := a.client.Do(ctx, call)
	if perr != nil {
		return nil, perr
	}

	var out embeddingResponse
	if perr := providers.Decode(resp.Body, &out); perr != nil {
		return nil, perr
	}

	if len(out.Data) != len(texts) {
		return nil, models.NewError(models.CodeBadResponse, fmt.Sprintf("%d embeddings for %d inputs", len(out.Data), len(texts)), false, nil)
	}

	sort.Slice(out.Data, func(i, j int) bool { return out.Data[i].Index < out.Data[j].Index })

	r := providers.NewResult(a, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = out.Model
	if r.Model == "" {
		r.Model = a.cfg.EmbeddingsModel
	}
	r.Version = r.Model
	r.Usage = &models.Usage{InputTokens: out.Usage.PromptTokens, Requests: 1}

	want := body.Dimensions
	for i, d := range out.Data {
		if want > 0 && len(d.Embedding) != want {
			r.Warn("%s embedding has %d dimensions, %d asked: dropped", texts[i].kind, len(d.Embedding), want)
			continue
		}

		r.Ensure().Embeddings = append(r.Ensure().Embeddings, models.Embedding{
			Type:       texts[i].kind,
			Provider:   providers.OpenAIEmbeddings,
			Model:      r.Model,
			Version:    r.Model,
			Dimensions: len(d.Embedding),
			SourceHash: req.SHA256,
			InputHash:  providers.Hash(texts[i].text),
			Vector:     d.Embedding,
		})
	}

	if r.Out == nil || len(r.Out.Embeddings) == 0 {
		r.Status = models.StatusFailed
		r.Error = models.NewError(models.CodeInvalidEmbedding, "no valid embedding", false, nil)
	} else if len(r.Out.Embeddings) < len(texts) {
		r.Status = models.StatusPartial
	}

	return r, nil
}

// cutRunes keeps at most n bytes on a rune boundary.
func cutRunes(s string, n int) string {
	if len(s) <= n {
		return s
	}

	for n > 0 && s[n]&0xC0 == 0x80 {
		n--
	}

	return s[:n]
}

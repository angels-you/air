package local

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"sort"
	"sync"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/runpod"
	"github.com/angels-you/air/models"
	clap "github.com/angels-you/air/services/clap/client"
)

// CLAPConfig are the CLAP_* keys.
type CLAPConfig struct {
	ServiceConfig
	Runpod         runpod.Config `env:"-"`
	Checkpoint     string        `env:"CHECKPOINT"`      // expected revision of the model of the service, empty: any
	SegmentSeconds float64       `env:"SEGMENT_SECONDS"` // window, the model sees at most 10 seconds
	SegmentOverlap float64       `env:"SEGMENT_OVERLAP"`
	ReturnSegments bool          `env:"RETURN_SEGMENTS"` // the vector of every window too
	PromptsDir     string        `env:"PROMPTS_DIR"`     // zero-shot dictionaries, empty: PROMPTS_DIR
	Top            int           `env:"TOP"`             // labels kept per dictionary, 0: 10
}

// clapDictionaries are the zero-shot dictionaries of prompts/ and the
// Output.Data keys of their tags.
var clapDictionaries = []string{"genres", "moods", "instruments", "vocals", "activities", "eras"}

type clapAdapter struct {
	cfg      CLAPConfig
	once     sync.Once
	dicts    map[string][]clap.Label
	missing  []string
	remote   *runpod.Client
	setupErr error
}

// NewCLAP selects the local or Runpod transport, preserving the same output.
func NewCLAP(cfg CLAPConfig) *Service {
	return (&clapAdapter{cfg: cfg}).service(nil)
}

// service builds the adapter with the default or a supplied GPU transport.
func (a *clapAdapter) service(transport http.RoundTripper) *Service {
	cfg := a.cfg
	s := &Service{
		name: "clap", cfg: cfg.ServiceConfig, verified: true,
		caps: []models.Capability{models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments, models.CapabilityVocals, models.CapabilityAudioEmbedding},
		spec: audio.WAV48Mono, ping: a.ping, run: a.analyze,
	}
	if cfg.Device == "runpod" {
		// Use a metadata-free full-length file that fits the HTTP request.
		s.spec = audio.Spec{Codec: "mp3", Bitrate: 128, SampleRate: 48000, Channels: 1}
		s.remote = &a.cfg.Runpod
		a.remote, a.setupErr = runpod.New(cfg.Runpod, transport)
	}
	if !cfg.ReturnSegments {
		s.after, s.input = []string{providers.Condense}, condensed
	}
	return s
}

// ping checks a local container. Remote checks must not wake a GPU.
func (a *clapAdapter) ping(ctx context.Context) error {
	c, err := clap.New(a.cfg.URL, a.cfg.APIKey, &http.Client{})
	if err != nil {
		return err
	}
	return c.Health(ctx)
}

// load reads the prompt dictionaries once per service.
func (a *clapAdapter) load() {
	a.dicts, a.missing = clap.LoadDictionaries(clapPrompts(a.cfg), clapDictionaries...)
}

// analyze uses the same windowing, tag dictionaries and result parser on both transports.
func (a *clapAdapter) analyze(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
	a.once.Do(a.load)
	cfg := a.cfg
	o := clap.Options{SegmentSeconds: cfg.SegmentSeconds, SegmentOverlap: &cfg.SegmentOverlap, IncludeSegments: cfg.ReturnSegments && req.Options.AudioEmbeddings, Top: cfg.Top, Dictionaries: a.dicts}
	r, err := a.send(ctx, f.Path, o)
	if err != nil {
		return nil, clapFailure(err)
	}
	out := clapOutput(r, req.Options.AudioEmbeddings)
	for _, name := range a.missing {
		out.Partial = true
		out.Warnings = append(out.Warnings, "zero-shot dictionary "+name+".json not found: no "+name)
	}
	if cfg.Model != "" && cfg.Model != r.Model {
		out.Warnings = append(out.Warnings, fmt.Sprintf("the service runs %s, CLAP_MODEL is %s", r.Model, cfg.Model))
	}
	if cfg.Checkpoint != "" && cfg.Checkpoint != r.Revision {
		out.Warnings = append(out.Warnings, fmt.Sprintf("the service runs revision %s, CLAP_CHECKPOINT is %s", r.Revision, cfg.Checkpoint))
	}
	return out, nil
}

// send never falls back to a local URL when the Runpod configuration is incomplete.
func (a *clapAdapter) send(ctx context.Context, path string, opt clap.Options) (*clap.Result, error) {
	if a.cfg.Device == "runpod" {
		if a.setupErr != nil {
			return nil, a.setupErr
		}
		return a.remote.AnalyzeFile(ctx, path, opt, a.cfg.Model, a.cfg.Checkpoint)
	}
	c, err := clap.New(a.cfg.URL, a.cfg.APIKey, &http.Client{})
	if err != nil {
		return nil, err
	}
	return c.AnalyzeFile(ctx, path, opt)
}

// clapPrompts is the folder of the zero-shot dictionaries.
func clapPrompts(cfg CLAPConfig) string {
	if cfg.PromptsDir != "" {
		return cfg.PromptsDir
	}

	if dir := os.Getenv("PROMPTS_DIR"); dir != "" {
		return dir
	}

	return "/etc/reporter/prompts"
}

// clapFailure maps an error of the client to a provider error.
func clapFailure(err error) error {
	var e *clap.Error
	switch {
	case errors.As(err, &e):
		return Failure(e.Status, e.Code, e.Message)
	case errors.Is(err, context.Canceled):
		return err
	case errors.Is(err, context.DeadlineExceeded):
		return Failure(0, "timeout", err.Error())
	}

	return Failure(0, "", err.Error())
}

// clapOutput maps the answer of the service. Tag scores are cosine
// similarities of a label text and the audio: ranks inside a dictionary,
// not probabilities. embeddings false leaves the vectors out.
func clapOutput(r *clap.Result, embeddings bool) *Output {
	out := &Output{
		Model:     r.Model,
		Version:   r.Revision,
		ElapsedMS: r.ElapsedMS,
		Features:  map[string]any{},
		Data:      map[string]any{},
		Warnings:  append([]string(nil), r.Warnings...),
	}

	if r.DurationSeconds > 0 {
		seconds := r.DurationSeconds
		out.AudioSeconds = &seconds
	}

	// how the track was cut
	if r.SegmentsUsed > 0 {
		out.Features["segments"] = r.SegmentsUsed
		out.Features["segment_seconds"] = r.SegmentSeconds
		out.Features["segment_overlap"] = r.SegmentOverlap
	}

	// how alike the windows are: low values say the track changes a lot
	if r.Cohesion != nil && r.SegmentsUsed > 1 {
		out.Features["segment_cohesion_mean"] = r.Cohesion.Mean
		out.Features["segment_cohesion_min"] = r.Cohesion.Min
	}

	// tags, in the order of the service: best first
	names := make([]string, 0, len(r.Tags))
	for name := range r.Tags {
		names = append(names, name)
	}
	sort.Strings(names)

	for _, name := range names {
		list := make([]any, 0, len(r.Tags[name]))
		for _, t := range r.Tags[name] {
			if t.Label == "" {
				continue
			}

			list = append(list, map[string]any{"label": t.Label, "score": t.Score, "support": t.Support})
		}

		if len(list) > 0 {
			out.Data[name] = list
		}
	}

	if len(r.Tags) > 0 {
		score := r.ScoreType
		if score == "" {
			score = clap.ScoreCosine
		}

		out.Data["score_type"] = score
		out.Data["score_note"] = "score: cosine similarity of the label text and the audio, comparable only inside one dictionary, not a probability; support: share of the windows with the label in their top 3"
	}

	if !embeddings {
		return out
	}

	// the track vector
	yes := true
	err := clap.Valid(r.Embedding, r.Dimensions)
	if err != nil || !r.Normalized {
		out.Partial = true
		out.Warnings = append(out.Warnings, "track embedding dropped: not a valid unit vector")
		return out
	}

	aggregation := r.Aggregation
	if aggregation == "" {
		aggregation = "mean_pooling"
	}

	out.Embeddings = append(out.Embeddings, models.Embedding{
		Type: models.EmbeddingAudio, Model: r.Model, Version: r.Revision,
		Dimensions: r.Dimensions, Normalized: &yes, Aggregation: aggregation,
		Segments: r.SegmentsUsed, Vector: r.Embedding,
	})

	// the windows, when the service was asked for them
	dropped := 0
	for _, s := range r.Segments {
		if s.Embedding == nil {
			continue
		}

		if clap.Valid(s.Embedding, r.Dimensions) != nil || s.End <= s.Start {
			dropped++
			continue
		}

		out.Embeddings = append(out.Embeddings, models.Embedding{
			Type: models.EmbeddingAudioSegments, Model: r.Model, Version: r.Revision,
			Dimensions: r.Dimensions, Normalized: &yes, Aggregation: "none",
			Segment: &models.AnalyzedSegment{Start: s.Start, End: s.End},
			Vector:  s.Embedding,
		})
	}

	if dropped > 0 {
		out.Partial = true
		out.Warnings = append(out.Warnings, fmt.Sprintf("%d segment embeddings dropped: invalid", dropped))
	}

	return out
}

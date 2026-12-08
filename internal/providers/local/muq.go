package local

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"sort"
	"sync"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	muq "github.com/angels-you/air/services/muq/client"
)

// MuQConfig are the MUQ_* keys.
type MuQConfig struct {
	ServiceConfig
	ReturnSegments bool   `env:"RETURN_SEGMENTS"` // the vector of every window too
	PromptsDir     string `env:"PROMPTS_DIR"`     // zero-shot dictionaries, empty: PROMPTS_DIR
	Top            int    `env:"TOP"`             // labels kept per dictionary, 0: the service default (10)
}

// NewMuQ is the muq service (services/muq) with the default settings.
func NewMuQ(cfg ServiceConfig) *Service {
	return NewMuQWith(MuQConfig{ServiceConfig: cfg})
}

// NewMuQWith is the muq service: a MuQ embedding of the track, a
// MuQ-MuLan embedding of the track (a joint music-text space: another
// vector space, its own entry, never compared or averaged with MuQ) and
// MuQ-MuLan zero-shot tags against the dictionaries of
// prompts/. The service embeds a label prompt once and keeps it, so
// sending the dictionaries with every track costs nothing after the first.
// It reads the condensed version of the track when there is one, unless
// MUQ_RETURN_SEGMENTS is set: the windows are those of the whole track.
func NewMuQWith(cfg MuQConfig) *Service {
	var (
		once    sync.Once
		labels  map[string][]muq.Label
		missing []string
	)

	c := muq.New(cfg.URL, cfg.APIKey)
	c.HTTP = &http.Client{}

	s := &Service{
		name: "muq", cfg: cfg.ServiceConfig, verified: true,
		caps: []models.Capability{models.CapabilityAudioEmbedding, models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments, models.CapabilityVocals},
		spec: audio.Spec{Codec: "wav", SampleRate: 24000, Channels: 1},
		ping: func(ctx context.Context) error {
			_, err := c.Ready(ctx)
			return err
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {

			// the dictionaries are read once per process
			once.Do(func() {
				labels, missing = muq.LoadLabels(muqPrompts(cfg), muq.Dictionaries...)
			})

			o := muq.Options{Labels: labels, Segments: cfg.ReturnSegments && req.Options.AudioEmbeddings}
			if cfg.Top > 0 {
				o.TopK = &cfg.Top
			}

			r, err := c.AnalyzeFile(ctx, f.Path, o)
			if err != nil {
				return nil, muqFailure(ctx, err)
			}

			out := muqOutput(r, req.Options.AudioEmbeddings)

			for _, name := range missing {
				out.Partial = true
				out.Warnings = append(out.Warnings, "zero-shot dictionary "+name+".json not found: no "+name)
			}

			return out, nil
		},
	}

	if !cfg.ReturnSegments {
		s.after, s.input = []string{providers.Condense}, condensed
	}

	return s
}

// muqPrompts is the folder of the zero-shot dictionaries.
func muqPrompts(cfg MuQConfig) string {
	if cfg.PromptsDir != "" {
		return cfg.PromptsDir
	}

	if dir := os.Getenv("PROMPTS_DIR"); dir != "" {
		return dir
	}

	return "/etc/reporter/prompts"
}

// muqFailure maps an error of the client to a provider error. The client
// wraps transport errors, so the context says whether the job was
// cancelled or ran out of time.
func muqFailure(ctx context.Context, err error) error {
	var e *muq.Error
	switch {
	case errors.Is(ctx.Err(), context.Canceled):
		return context.Canceled
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		return Failure(0, "timeout", err.Error())
	case errors.As(err, &e):
		return Failure(e.Status, e.Code, e.Message)
	}

	return Failure(0, "", err.Error())
}

// muqOutput maps the answer of the service. The two vectors are separate
// embeddings with their own model and version. Tag scores are cosine
// similarities of a label text and the audio in the MuQ-MuLan space:
// ranks inside a dictionary, not probabilities. embeddings false leaves
// the vectors out.
func muqOutput(r *muq.Analysis, embeddings bool) *Output {
	out := &Output{
		Version:   r.Version,
		ElapsedMS: r.ElapsedMS,
		Features:  map[string]any{},
		Data:      map[string]any{},
		Warnings:  append([]string(nil), r.Warnings...),
	}

	if r.Duration > 0 {
		seconds := r.Duration
		out.AudioSeconds = &seconds
	}

	// the models that answered
	switch {
	case r.MuQ != nil && r.MuLan != nil:
		out.Model = r.MuQ.Model + "+" + r.MuLan.Model
	case r.MuQ != nil:
		out.Model = r.MuQ.Model
	case r.MuLan != nil:
		out.Model = r.MuLan.Model
	}

	// how the track was cut
	if v := r.MuQ; v != nil {
		out.Features["muq_windows"] = v.Windows
		out.Features["muq_window_seconds"] = v.WindowSeconds
		if v.Layer != nil {
			out.Features["muq_layer"] = *v.Layer
		}
	} else {
		out.Partial = true
		out.Warnings = append(out.Warnings, "the service runs without the muq model: no MuQ embedding")
	}

	if v := r.MuLan; v != nil {
		out.Features["mulan_windows"] = v.Windows
		out.Features["mulan_window_seconds"] = v.WindowSeconds

		// how alike the windows are: low values say the track changes a lot
		if v.Cohesion != nil && v.Windows > 1 {
			out.Features["mulan_cohesion_mean"] = v.Cohesion.Mean
			out.Features["mulan_cohesion_min"] = v.Cohesion.Min
		}
	} else {
		out.Partial = true
		out.Warnings = append(out.Warnings, "the service runs without the mulan model: no MuQ-MuLan embedding and no tags")
	}

	if r.MuLan != nil {
		muqTags(out, r.Tags, r.MuLan.Model)
	}

	if !embeddings {
		return out
	}

	muqEmbeddings(out, r.MuQ, muqVersion(r.MuQ))
	muqEmbeddings(out, r.MuLan, muqVersion(r.MuLan))

	return out
}

// muqTags puts the tag sets into Data, best first as the service sent them.
func muqTags(out *Output, t *muq.Tags, model string) {
	if t == nil || len(t.Sets) == 0 {
		return
	}

	names := make([]string, 0, len(t.Sets))
	for name := range t.Sets {
		names = append(names, name)
	}
	sort.Strings(names)

	found := false
	for _, name := range names {
		list := make([]any, 0, len(t.Sets[name]))
		for _, s := range t.Sets[name] {
			if s.Label == "" || math.IsNaN(s.Score) || math.IsInf(s.Score, 0) {
				continue
			}

			list = append(list, map[string]any{"label": s.Label, "score": s.Score, "support": s.Support})
		}

		if len(list) > 0 {
			out.Data[name] = list
			found = true
		}
	}

	if !found {
		return
	}

	score := t.ScoreType
	if score == "" {
		score = "cosine_similarity"
	}

	out.Data["score_type"] = score
	out.Data["score_note"] = "score: cosine similarity of the label text and the audio in the MuQ-MuLan space, comparable only inside one dictionary, not a probability; support: share of the 10 s windows with the label in their top 3; the model does not understand negation (no_vocals): vocal presence cannot be read from the vocals set"
	out.Data["tags_model"] = model
	if t.LabelsHash != "" {
		out.Data["labels_hash"] = t.LabelsHash
	}
}

// muqVersion is the version of a vector space: the pinned revision of the
// weights and, for MuQ, the pooled layer (another layer is another space).
func muqVersion(v *muq.Vector) string {
	if v == nil {
		return ""
	}

	if v.Layer != nil {
		return fmt.Sprintf("%s/layer%d", v.Revision, *v.Layer)
	}

	return v.Revision
}

// muqEmbeddings appends the track vector of one model and its windows.
// A vector that is not a finite unit vector of the declared size is
// dropped with a warning, never repaired.
func muqEmbeddings(out *Output, v *muq.Vector, version string) {
	if v == nil {
		return
	}

	if v.Model == "" || v.Revision == "" || !v.Normalized || !muqUnit(v.Vector, v.Dimensions) {
		out.Partial = true
		out.Warnings = append(out.Warnings, "embedding of "+v.Model+" dropped: not a valid unit vector")
		return
	}

	yes := true
	aggregation := v.Pooling
	if aggregation == "" {
		aggregation = "mean_pooling"
	}

	out.Embeddings = append(out.Embeddings, models.Embedding{
		Type: models.EmbeddingAudio, Model: v.Model, Version: version,
		Dimensions: v.Dimensions, Normalized: &yes, Aggregation: aggregation,
		Segments: v.Windows, Vector: v.Vector,
	})

	// the windows, when the service was asked for them
	dropped := 0
	for _, s := range v.Segments {
		if !muqUnit(s.Vector, v.Dimensions) || s.End <= s.Start {
			dropped++
			continue
		}

		out.Embeddings = append(out.Embeddings, models.Embedding{
			Type: models.EmbeddingAudioSegments, Model: v.Model, Version: version,
			Dimensions: v.Dimensions, Normalized: &yes, Aggregation: "none",
			Segment: &models.AnalyzedSegment{Start: s.Start, End: s.End},
			Vector:  s.Vector,
		})
	}

	if dropped > 0 {
		out.Partial = true
		out.Warnings = append(out.Warnings, fmt.Sprintf("%d window embeddings of %s dropped: invalid", dropped, v.Model))
	}
}

// muqUnit reports a finite unit vector of n values.
func muqUnit(v []float32, n int) bool {
	if n <= 0 || len(v) != n {
		return false
	}

	sum := 0.0
	for _, x := range v {
		f := float64(x)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return false
		}

		sum += f * f
	}

	return math.Abs(math.Sqrt(sum)-1) < 1e-3
}

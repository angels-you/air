package local

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strconv"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	mert "github.com/angels-you/air/services/mert/client"
)

// MERTConfig are the MERT_* keys.
type MERTConfig struct {
	ServiceConfig
	Revision       string  `env:"REVISION"`        // expected commit of the model of the service, empty: any
	Layer          string  `env:"LAYER"`           // mean (all hidden states), last or an index; empty: mean
	WindowSeconds  float64 `env:"WINDOW_SECONDS"`  // window of one forward pass, 0: the service default (5)
	ReturnSegments bool    `env:"RETURN_SEGMENTS"` // the vectors of the segments too
	SegmentSeconds float64 `env:"SEGMENT_SECONDS"` // length of a segment, 0: the service default (30)
}

// NewMERT is the mert service (services/mert) with the default layer
// choice and no segment vectors.
func NewMERT(cfg ServiceConfig) *Service {
	return NewMERTWith(MERTConfig{ServiceConfig: cfg})
}

// NewMERTWith is the mert service (services/mert): one music embedding
// of the whole track from m-a-p/MERT-v1-95M and, when configured, one
// per segment. The weights are CC BY-NC 4.0 (non-commercial); it runs
// whenever MERT_ENABLED is set. It reads the condensed version of the
// track when there is one, unless MERT_RETURN_SEGMENTS is set: the
// segments are those of the whole track.
func NewMERTWith(cfg MERTConfig) *Service {

	// client of the service; a bad url is reported by Check and ping
	client := func() (*mert.Client, error) {
		return mert.New(cfg.URL, cfg.APIKey, &http.Client{})
	}

	s := &Service{
		name: "mert", cfg: cfg.ServiceConfig, verified: true,
		caps: []models.Capability{models.CapabilityAudioEmbedding},
		spec: audio.Spec{Codec: "wav", SampleRate: 24000, Channels: 1},
		ping: func(ctx context.Context) error {
			c, err := client()
			if err != nil {
				return err
			}

			return c.Ready(ctx)
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			c, err := client()
			if err != nil {
				return nil, Failure(0, "", err.Error())
			}

			o := mert.Options{
				Layer:          cfg.Layer,
				WindowSeconds:  cfg.WindowSeconds,
				Segments:       cfg.ReturnSegments && req.Options.AudioEmbeddings,
				SegmentSeconds: cfg.SegmentSeconds,
			}

			r, err := c.EmbedFile(ctx, f.Path, o)
			if err != nil {
				return nil, mertFailure(err)
			}

			out := mertOutput(r, req.Options.AudioEmbeddings)

			if cfg.Model != "" && cfg.Model != r.Model {
				out.Warnings = append(out.Warnings, fmt.Sprintf("the service runs %s, MERT_MODEL is %s", r.Model, cfg.Model))
			}
			if cfg.Revision != "" && cfg.Revision != r.Revision {
				out.Warnings = append(out.Warnings, fmt.Sprintf("the service runs revision %s, MERT_REVISION is %s", r.Revision, cfg.Revision))
			}

			return out, nil
		},
	}

	if !cfg.ReturnSegments {
		s.after, s.input = []string{providers.Condense}, condensed
	}

	return s
}

// mertFailure maps an error of the client to a provider error.
func mertFailure(err error) error {
	var e *mert.Error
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

// mertVersion names the vector space inside the model: the commit of the
// weights, the layer choice and the window. Vectors of different
// versions never compare.
func mertVersion(r *mert.Result) string {
	layer := string(r.Layer)
	if layer == "" {
		layer = mert.LayerMean
	}

	return r.Revision + ";layer=" + layer + ";window=" + strconv.FormatFloat(r.WindowSeconds, 'f', -1, 64) + "s"
}

// mertOutput maps the answer of the service. The similarities are
// cosines of MERT vectors, not probabilities. embeddings false leaves
// the vectors out.
func mertOutput(r *mert.Result, embeddings bool) *Output {
	version := mertVersion(r)

	out := &Output{
		Model:     r.Model,
		Version:   version,
		ElapsedMS: r.ElapsedMS,
		Features:  map[string]any{},
		Data:      map[string]any{},
	}

	if r.Duration > 0 {
		seconds := r.Duration
		out.AudioSeconds = &seconds
	}

	// how the track was cut and pooled
	if r.Windows > 0 {
		out.Features["windows"] = r.Windows
		out.Features["window_seconds"] = r.WindowSeconds
	}
	if r.WindowsSilent > 0 {
		out.Features["windows_silent"] = r.WindowsSilent // left out of the vector
	}
	if r.Layer != "" {
		out.Data["layer"] = string(r.Layer)
	}
	if r.Layers > 0 {
		out.Data["layers"] = r.Layers
	}
	if r.Pooling != "" {
		out.Data["pooling"] = r.Pooling
	}
	if r.Frames > 0 {
		out.Data["frames"] = r.Frames
	}
	if r.Norm > 0 {
		out.Data["norm"] = r.Norm
	}

	// how alike the windows are: low values say the track changes a lot
	if s := r.WindowSimilarity; s != nil && r.Windows > 1 {
		out.Features["window_cohesion_mean"] = s.ToTrackMean
		out.Features["window_cohesion_min"] = s.ToTrackMin
		out.Features["window_cohesion_std"] = s.ToTrackStd
		if s.AdjacentMean != nil {
			out.Features["window_adjacent_mean"] = *s.AdjacentMean
		}
		if s.AdjacentMin != nil {
			out.Features["window_adjacent_min"] = *s.AdjacentMin
		}

		out.Data["cohesion_score_type"] = mert.ScoreCosine
		out.Data["cohesion_note"] = "cosine similarity of the MERT vector of a window to the track vector (cohesion) or to the next window (adjacent); MERT vectors share a large common part, so values are close to 1 and only compare with other MERT values, not a probability"
	}

	if !embeddings {
		return out
	}

	// the track vector
	if mert.Valid(r.Embedding, r.Dimensions) != nil || !r.Normalized {
		out.Partial = true
		out.Warnings = append(out.Warnings, "track embedding dropped: not a valid unit vector")
		return out
	}

	yes := true
	aggregation := r.Pooling
	if aggregation == "" {
		aggregation = "mean_pooling"
	}

	out.Embeddings = append(out.Embeddings, models.Embedding{
		Type: models.EmbeddingAudio, Model: r.Model, Version: version,
		Dimensions: r.Dimensions, Normalized: &yes, Aggregation: aggregation,
		Segments: r.Windows, Vector: r.Embedding,
	})

	// the segments, when the service was asked for them
	dropped := 0
	for _, s := range r.Segments {
		if mert.Valid(s.Embedding, r.Dimensions) != nil || s.End <= s.Start {
			dropped++
			continue
		}

		out.Embeddings = append(out.Embeddings, models.Embedding{
			Type: models.EmbeddingAudioSegments, Model: r.Model, Version: version,
			Dimensions: r.Dimensions, Normalized: &yes, Aggregation: aggregation,
			Segments: s.Windows,
			Segment:  &models.AnalyzedSegment{Start: s.Start, End: s.End},
			Vector:   s.Embedding,
		})
	}

	if dropped > 0 {
		out.Partial = true
		out.Warnings = append(out.Warnings, fmt.Sprintf("%d segment embeddings dropped: invalid", dropped))
	}

	return out
}

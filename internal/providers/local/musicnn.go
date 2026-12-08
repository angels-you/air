package local

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	musicnn "github.com/angels-you/air/services/musicnn/client"
)

// musicnnFloor is the lowest mean score of a tag that is kept: the taggers
// answer every one of their 50 tags, most of them near zero.
const musicnnFloor = 0.05

// musicnnBuckets are the Output.Data keys of the tags, in this order.
var musicnnBuckets = []string{"genres", "moods", "instruments", "vocals", "eras", "tags"}

// musicnnMTT sorts the 50 tags of MTT_musicnn (MagnaTagATune) into the
// buckets; a tag that is not here goes to "tags".
var musicnnMTT = map[string]string{
	"classical": "genres", "techno": "genres", "electronic": "genres", "rock": "genres",
	"ambient": "genres", "indian": "genres", "opera": "genres", "pop": "genres",
	"new age": "genres", "dance": "genres", "country": "genres", "metal": "genres",

	"soft": "moods", "weird": "moods",

	"guitar": "instruments", "strings": "instruments", "drums": "instruments", "piano": "instruments",
	"violin": "instruments", "synth": "instruments", "harpsichord": "instruments", "flute": "instruments",
	"sitar": "instruments", "harp": "instruments", "cello": "instruments",

	"vocal": "vocals", "vocals": "vocals", "voice": "vocals", "singing": "vocals",
	"female": "vocals", "woman": "vocals", "female vocal": "vocals", "female voice": "vocals",
	"male": "vocals", "man": "vocals", "male vocal": "vocals", "male voice": "vocals",
	"no vocals": "vocals", "no vocal": "vocals", "no voice": "vocals",
	"choir": "vocals", "choral": "vocals",

	// tempo, loudness and the rest
	"slow": "tags", "fast": "tags", "loud": "tags", "quiet": "tags", "beat": "tags",
	"beats": "tags", "solo": "tags", "classic": "tags",
}

// musicnnMSD sorts the 50 tags of MSD_musicnn (Million Song Dataset,
// last.fm tags), lower case.
var musicnnMSD = map[string]string{
	"rock": "genres", "pop": "genres", "alternative": "genres", "indie": "genres",
	"electronic": "genres", "dance": "genres", "alternative rock": "genres", "jazz": "genres",
	"metal": "genres", "classic rock": "genres", "soul": "genres", "indie rock": "genres",
	"electronica": "genres", "folk": "genres", "punk": "genres", "blues": "genres",
	"hard rock": "genres", "ambient": "genres", "experimental": "genres", "hip-hop": "genres",
	"country": "genres", "easy listening": "genres", "funk": "genres", "electro": "genres",
	"heavy metal": "genres", "progressive rock": "genres", "rnb": "genres", "indie pop": "genres",
	"house": "genres",

	"beautiful": "moods", "chillout": "moods", "mellow": "moods", "chill": "moods",
	"party": "moods", "sexy": "moods", "sad": "moods", "happy": "moods",

	"guitar": "instruments",

	"female vocalists": "vocals", "female vocalist": "vocals", "male vocalists": "vocals",
	"instrumental": "vocals",

	"00s": "eras", "90s": "eras", "80s": "eras", "70s": "eras", "60s": "eras", "oldies": "eras",

	"acoustic": "tags", "catchy": "tags",
}

// NewMusiCNN is the musicnn service (services/musicnn): the tags of the
// MSD_musicnn and MTT_musicnn taggers and their penultimate layer as
// music embeddings. MUSICNN_MODEL names the model of the typed tags
// (MSD_musicnn when empty); the other models stay under their own key:
// scores of different models are never mixed. It reads the condensed
// version of the track when there is one: its answer has no times.
func NewMusiCNN(cfg ServiceConfig) *Service {

	// client of the service
	client := func() *musicnn.Client {
		c := musicnn.New(cfg.URL)
		c.Token = cfg.APIKey
		return c
	}

	return &Service{
		name: "musicnn", cfg: cfg, verified: true,
		caps:  []models.Capability{models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments, models.CapabilityVocals, models.CapabilityAudioEmbedding},
		spec:  audio.WAV16Mono,
		after: []string{providers.Condense},
		input: condensed,
		ping: func(ctx context.Context) error {
			_, err := client().Health(ctx)
			return err
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			r, err := client().AnalyzeFile(ctx, f.Path, musicnn.Options{NoEmbeddings: !req.Options.AudioEmbeddings})
			if err != nil {
				return nil, musicnnFailure(err)
			}

			return musicnnOutput(r, cfg.Model, req.Options.AudioEmbeddings), nil
		},
	}
}

// musicnnFailure maps an error of the client to a provider error.
func musicnnFailure(err error) error {
	var e *musicnn.Error
	switch {
	case errors.As(err, &e):
		return Failure(e.Status, e.Code, e.Message)
	case errors.Is(err, context.Canceled):
		return err
	case errors.Is(err, context.DeadlineExceeded):
		return Failure(0, "timeout", err.Error())
	case errors.Is(err, musicnn.ErrAnswer):
		return models.NewError(models.CodeBadResponse, providers.Cut(err.Error(), 200), false, nil)
	}

	return Failure(0, "", err.Error())
}

// musicnnScore names the score of a model: the sigmoid output of that
// tagger averaged over the windows, not a calibrated probability.
func musicnnScore(model string) string {
	return musicnn.ScoreSigmoid + "_" + strings.ToLower(model)
}

// musicnnBucket is the bucket of a tag of a model.
func musicnnBucket(model, label string) string {
	table := musicnnMSD
	if strings.HasPrefix(model, "MTT") {
		table = musicnnMTT
	}

	if b, ok := table[label]; ok {
		return b
	}

	return "tags"
}

// musicnnTags sorts the tags of one model into the buckets, best first.
// Tags under the floor and tags without a finite score are left out.
func musicnnTags(m *musicnn.ModelResult) map[string][]any {
	type scored struct {
		bucket string
		mean   float64
		item   map[string]any
	}

	var list []scored
	for _, t := range m.Tags {
		label := strings.ToLower(strings.TrimSpace(t.Tag))
		if label == "" || t.Mean == nil || providers.Float(*t.Mean) == nil || *t.Mean < musicnnFloor {
			continue
		}

		item := map[string]any{"label": label, "score": *t.Mean}
		if t.Max != nil && providers.Float(*t.Max) != nil {
			item["max"] = *t.Max
		}
		if t.Std != nil && providers.Float(*t.Std) != nil {
			item["std"] = *t.Std
		}

		list = append(list, scored{bucket: musicnnBucket(m.Model, label), mean: *t.Mean, item: item})
	}

	sort.SliceStable(list, func(i, j int) bool { return list[i].mean > list[j].mean })

	out := map[string][]any{}
	for _, s := range list {
		out[s.bucket] = append(out[s.bucket], s.item)
	}

	return out
}

// musicnnOutput maps the answer of the service. The tags of the primary
// model fill the typed buckets of Data; every other model keeps its
// buckets under its own lower case name with its own score_type.
// embeddings false leaves the vectors out.
func musicnnOutput(r *musicnn.Result, primary string, embeddings bool) *Output {
	version := r.Version
	if r.Revision != "" {
		version += "+" + r.Revision
	}

	out := &Output{
		Version:   version,
		ElapsedMS: r.ElapsedMS,
		Features:  map[string]any{},
		Data:      map[string]any{},
	}

	if r.AnalyzedSeconds > 0 {
		seconds := r.AnalyzedSeconds
		out.AudioSeconds = &seconds
	}

	// how the track was cut
	out.Features["windows"] = r.Windows
	if r.WindowSeconds > 0 {
		out.Features["window_seconds"] = r.WindowSeconds
	}

	// the model of the typed tags: the asked one, else MSD, else the first
	if primary == "" {
		primary = musicnn.ModelMSD
	}

	chosen := -1
	for i := range r.Models {
		if r.Models[i].Model == primary {
			chosen = i
			break
		}
	}

	if chosen < 0 {
		chosen = 0
		out.Warnings = append(out.Warnings, fmt.Sprintf("the service did not run %s, typed tags are of %s", primary, r.Models[0].Model))
	}

	out.Model = r.Models[chosen].Model

	var names []string
	for i := range r.Models {
		m := &r.Models[i]
		if m.Model == "" {
			continue
		}

		names = append(names, m.Model)
		tags := musicnnTags(m)
		if len(tags) == 0 {
			out.Partial = true
			out.Warnings = append(out.Warnings, m.Model+" returned no tag over the floor")
		}

		if i == chosen {
			for _, b := range musicnnBuckets {
				if len(tags[b]) > 0 {
					out.Data[b] = tags[b]
				}
			}

			out.Data["score_type"] = musicnnScore(m.Model)
		} else if len(tags) > 0 {
			block := map[string]any{"score_type": musicnnScore(m.Model)}
			if m.Dataset != "" {
				block["dataset"] = m.Dataset
			}
			for _, b := range musicnnBuckets {
				if len(tags[b]) > 0 {
					block[b] = tags[b]
				}
			}

			out.Data[strings.ToLower(m.Model)] = block
		}

		if embeddings {
			musicnnEmbedding(out, r, m)
		}
	}

	out.Features["models"] = names
	out.Data["tags_model"] = out.Model
	if d := r.Models[chosen].Dataset; d != "" {
		out.Data["tags_dataset"] = d
	}
	out.Data["score_note"] = "score: sigmoid output of the tagger for the tag, mean over the 3 second windows of the track; max and std are over the same windows. Tags are scored independently (they do not sum to 1), are not calibrated probabilities and are comparable only inside one model. Voice tags describe how the voice sounds, not who the performer is."

	return out
}

// musicnnEmbedding adds the penultimate layer of one model as a music
// embedding: mean pooled over the windows, unit length. Vectors of
// different models are different spaces.
func musicnnEmbedding(out *Output, r *musicnn.Result, m *musicnn.ModelResult) {
	err := musicnn.Valid(m.Embedding, m.EmbeddingDim)
	if err != nil || !m.EmbeddingNormalized || !musicnn.Unit(m.Embedding) {
		out.Partial = true
		out.Warnings = append(out.Warnings, m.Model+" embedding dropped: not a valid unit vector")
		return
	}

	aggregation := m.EmbeddingAggregation
	if aggregation == "" {
		aggregation = "mean_pooling"
	}

	yes := true
	out.Embeddings = append(out.Embeddings, models.Embedding{
		Type: models.EmbeddingAudio, Model: m.Model, Version: out.Version,
		Dimensions: m.EmbeddingDim, Normalized: &yes, Aggregation: aggregation,
		Segments: r.Windows, Vector: m.Embedding,
	})
}

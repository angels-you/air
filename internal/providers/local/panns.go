package local

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/embeddings"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	panns "github.com/angels-you/air/services/panns/client"
)

// Cnn14 scores of music are small: "Music" is near 0.8-0.9 and every other
// class of a dense mix stays far below 0.5 (a sung track has "Singing"
// near 0.05-0.1 per window, an instrumental near 0.01). The limits below
// were set on the test tracks of AIR; they pick what is reported, the
// scores themselves are passed as they are.
const (
	// a class is reported when its mean over the windows or its highest
	// window reaches these scores
	pannsMinMean = 0.01
	pannsMinMax  = 0.1

	// the vocals bucket is stricter: "Speech" leaks near 0.03 into
	// instrumental music
	pannsVocalMean = 0.03

	// the classes outside music (Zing, Vehicle, Animal, ...) are noisy
	pannsOtherMean = 0.02
	pannsOtherMax  = 0.2

	pannsBucketMax = 12  // classes per bucket
	pannsTopTags   = 20  // classes of features.top_tags
	pannsTimeline  = 100 // steps of data.timeline at most (Sanitize cuts lists at 100)

	// a window counts as sung when "Singing" reaches this
	pannsSinging = 0.02
)

// pannsBuckets sorts the AudioSet classes Cnn14 knows into the tag lists
// of AIR. The labels are the display names of class_labels_indices.csv;
// the membership follows the AudioSet ontology: the descendants of
// "Musical instrument", "Music genre", "Music mood" and, for vocals, of
// "Speech", "Shout", "Screaming", "Whispering", "Singing" and "Humming"
// plus "Beatboxing". Choir, Chant and Mantra sit under both singing and
// instruments or genres in the ontology: they are vocals here. A class
// that is in no bucket (Music, Song, Background music, Applause, ...) goes
// to "tags". The vocal labels describe how the audio sounds to the model,
// never who performs: they are kept as the AudioSet names.
var pannsBuckets = map[string][]string{
	"instruments": {
		"Cowbell", "Musical instrument", "Plucked string instrument", "Guitar", "Electric guitar",
		"Bass guitar", "Acoustic guitar", "Steel guitar, slide guitar", "Tapping (guitar technique)",
		"Strum", "Banjo", "Sitar", "Mandolin", "Zither", "Ukulele", "Keyboard (musical)", "Piano",
		"Electric piano", "Organ", "Electronic organ", "Hammond organ", "Synthesizer", "Sampler",
		"Harpsichord", "Percussion", "Drum kit", "Drum machine", "Drum", "Snare drum", "Rimshot",
		"Drum roll", "Bass drum", "Timpani", "Tabla", "Cymbal", "Hi-hat", "Wood block", "Tambourine",
		"Rattle (instrument)", "Maraca", "Gong", "Tubular bells", "Mallet percussion",
		"Marimba, xylophone", "Glockenspiel", "Vibraphone", "Steelpan", "Orchestra", "Brass instrument",
		"French horn", "Trumpet", "Trombone", "Bowed string instrument", "String section",
		"Violin, fiddle", "Pizzicato", "Cello", "Double bass", "Wind instrument, woodwind instrument",
		"Flute", "Saxophone", "Clarinet", "Harp", "Bell", "Church bell", "Jingle bell", "Bicycle bell",
		"Tuning fork", "Chime", "Wind chime", "Change ringing (campanology)", "Harmonica", "Accordion",
		"Bagpipes", "Didgeridoo", "Shofar", "Theremin", "Singing bowl",
		"Scratching (performance technique)",
	},
	"genres": {
		"Pop music", "Hip hop music", "Rock music", "Heavy metal", "Punk rock", "Grunge",
		"Progressive rock", "Rock and roll", "Psychedelic rock", "Rhythm and blues", "Soul music",
		"Reggae", "Country", "Swing music", "Bluegrass", "Funk", "Folk music", "Middle Eastern music",
		"Jazz", "Disco", "Classical music", "Opera", "Electronic music", "House music", "Techno",
		"Dubstep", "Drum and bass", "Electronica", "Electronic dance music", "Ambient music",
		"Trance music", "Music of Latin America", "Salsa music", "Flamenco", "Blues",
		"Music for children", "New-age music", "Vocal music", "A capella", "Music of Africa", "Afrobeat",
		"Christian music", "Gospel music", "Music of Asia", "Carnatic music", "Music of Bollywood",
		"Ska", "Traditional music", "Independent music",
	},
	"moods": {
		"Happy music", "Funny music", "Sad music", "Tender music", "Exciting music", "Angry music",
		"Scary music",
	},
	"vocals": {
		"Speech", "Male speech, man speaking", "Female speech, woman speaking",
		"Child speech, kid speaking", "Conversation", "Narration, monologue", "Babbling",
		"Speech synthesizer", "Shout", "Bellow", "Whoop", "Yell", "Battle cry", "Children shouting",
		"Screaming", "Whispering", "Singing", "Choir", "Yodeling", "Chant", "Mantra", "Male singing",
		"Female singing", "Child singing", "Synthetic singing", "Rapping", "Humming", "Beatboxing",
	},
}

// pannsBucket is the bucket of every label of pannsBuckets.
var pannsBucket = func() map[string]string {
	out := map[string]string{}
	for bucket, labels := range pannsBuckets {
		for _, label := range labels {
			out[label] = bucket
		}
	}

	return out
}()

// pannsFeatures are the classes with their own features (the mean and
// the highest window) and their own line in the timeline.
var pannsFeatures = map[string]string{
	"Music":   "music",
	"Speech":  "speech",
	"Singing": "singing",
}

// NewPANNs is the panns service (services/panns): the 527 AudioSet
// classes of Cnn14 over 10 second windows of the 32000 Hz mono mix and
// its 2048-d embedding, mean pooled over the windows. It reads the
// condensed version of the track when there is one; the timeline is then
// left out: its even steps are steps of the condensed audio, not of the
// track.
func NewPANNs(cfg ServiceConfig) *Service {
	c := panns.New(cfg.URL)
	c.APIKey = cfg.APIKey
	c.HTTP.Timeout = cfg.Timeout

	return &Service{
		name: "panns", cfg: cfg, verified: true,
		caps: []models.Capability{
			models.CapabilityInstruments, models.CapabilityGenre, models.CapabilityMood,
			models.CapabilityVocals, models.CapabilityAudioEmbedding,
		},
		spec:  audio.WAV32Mono,
		after: []string{providers.Condense},
		input: condensed,
		ping: func(ctx context.Context) error {
			return pannsFailure(ctx, c.Ready(ctx))
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			r, err := c.AnalyzeFile(ctx, f.Path, panns.Options{TopK: pannsTopTags})
			if err != nil {
				return nil, pannsFailure(ctx, err)
			}

			out, err := pannsOutput(r)
			if err == nil && f.Condensed() {
				delete(out.Data, "timeline")
			}

			return out, err
		},
	}
}

// pannsFailure maps an error of the client to a provider error.
func pannsFailure(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}

	if ctx.Err() != nil {
		return ctx.Err()
	}

	var e *panns.HTTPError
	if errors.As(err, &e) {
		return Failure(e.StatusCode, "", e.Detail)
	}

	return Failure(0, "", err.Error())
}

// pannsOutput maps the answer of the service: the classes into the tag
// buckets, a few scores into features and the embedding, L2 normalized.
// An answer without the class columns is a bad response, never an empty
// result.
func pannsOutput(r *panns.Result) (*Output, error) {
	c := r.Classes
	n := len(c.Labels)
	if n == 0 || len(c.Mean) != n || len(c.Max) != n {
		return nil, models.NewError(models.CodeBadResponse, fmt.Sprintf("panns: %d labels, %d mean and %d max scores", n, len(c.Mean), len(c.Max)), false, nil)
	}

	for i := 0; i < n; i++ {
		if !pannsScore(c.Mean[i]) || !pannsScore(c.Max[i]) {
			return nil, models.NewError(models.CodeBadResponse, "panns: score of "+c.Labels[i]+" is not in 0..1", false, nil)
		}
	}

	out := &Output{
		Model:    r.Model,
		Version:  r.Version,
		Features: map[string]any{},
		Data: map[string]any{
			"score_type":     "sigmoid",
			"score_note":     "per class sigmoid output of Cnn14, mean over the windows; max is the highest window; multi-label, not calibrated probabilities, small for everything but Music",
			"classes":        n,
			"window_seconds": r.WindowSeconds,
			"windows":        r.WindowCount,
			"aggregation":    r.Aggregation,
		},
	}
	if r.Duration > 0 {
		out.AudioSeconds = &r.Duration
	}

	// classes by mean score, the label breaks ties
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool {
		if c.Mean[order[a]] != c.Mean[order[b]] {
			return c.Mean[order[a]] > c.Mean[order[b]]
		}

		return c.Labels[order[a]] < c.Labels[order[b]]
	})

	lists := map[string][]any{}
	var top []any
	for _, i := range order {
		tag := map[string]any{"label": c.Labels[i], "score": c.Mean[i], "max": c.Max[i]}
		if len(top) < pannsTopTags {
			top = append(top, tag)
		}

		if key, ok := pannsFeatures[c.Labels[i]]; ok {
			out.Features[key+"_mean"] = c.Mean[i]
			out.Features[key+"_max"] = c.Max[i]
		}

		bucket := pannsBucket[c.Labels[i]]
		if bucket == "" {
			bucket = "tags"
		}

		mean, peak := pannsMinMean, pannsMinMax
		switch bucket {
		case "vocals":
			mean = pannsVocalMean
		case "tags":
			mean, peak = pannsOtherMean, pannsOtherMax
		}
		if c.Mean[i] < mean && c.Max[i] < peak {
			continue
		}

		if len(lists[bucket]) < pannsBucketMax {
			lists[bucket] = append(lists[bucket], tag)
		}
	}

	for bucket, list := range lists {
		out.Data[bucket] = list
	}
	out.Features["top_tags"] = top
	out.Features["score_type"] = "sigmoid"

	pannsTimelineData(r, out)

	// the embedding
	switch {
	case len(r.Embedding) == 0:
		out.Partial = true
		out.Warnings = append(out.Warnings, "panns: no embedding in the answer")
	default:
		normalized := true
		e := models.Embedding{
			Type:        models.EmbeddingAudio,
			Provider:    "panns",
			Model:       r.Model,
			Version:     r.Version,
			Dimensions:  len(r.Embedding),
			Normalized:  &normalized,
			Aggregation: "mean_pooling",
			Segments:    r.WindowCount,
			Vector:      append([]float32(nil), r.Embedding...),
		}

		err := embeddings.Validate(&e)
		if err == nil && r.EmbeddingDim != len(r.Embedding) {
			err = fmt.Errorf("%d values, %d dimensions declared", len(r.Embedding), r.EmbeddingDim)
		}
		if err == nil && !embeddings.Normalize(e.Vector) {
			err = errors.New("the vector cannot be normalized")
		}

		if err != nil {
			out.Partial = true
			out.Warnings = append(out.Warnings, "panns: embedding skipped: "+err.Error())
			break
		}

		out.Embeddings = append(out.Embeddings, e)
	}

	return out, nil
}

// pannsTimelineData adds the scores of speech, singing and music along
// the track (one value per window, windows merged to at most 100 steps)
// and the share of the windows that sound sung.
func pannsTimelineData(r *panns.Result, out *Output) {
	t := r.Timeline
	n := len(t.Starts)
	if n == 0 || len(t.Ends) != n {
		return
	}

	group := (n + pannsTimeline - 1) / pannsTimeline
	line := map[string]any{"step_seconds": float64(r.WindowSeconds * group), "start": t.Starts[0], "end": t.Ends[n-1]}

	for label, key := range pannsFeatures {
		scores := t.Scores[label]
		if len(scores) != n {
			continue
		}

		// the steps: the mean of the windows of each
		var steps []any
		for i := 0; i < n; i += group {
			sum, count := 0.0, 0
			for j := i; j < n && j < i+group; j++ {
				if !pannsScore(scores[j]) {
					continue
				}
				sum += scores[j]
				count++
			}

			if count == 0 {
				steps = append(steps, nil)
				continue
			}
			steps = append(steps, round3(sum/float64(count)))
		}
		line[key] = steps
	}

	// the share of the windows that sound sung
	if scores := t.Scores["Singing"]; len(scores) == n {
		sung := 0
		for _, v := range scores {
			if v >= pannsSinging {
				sung++
			}
		}

		out.Features["singing_windows_ratio"] = round3(float64(sung) / float64(n))
		out.Features["singing_windows_threshold"] = pannsSinging
	}

	if len(line) > 3 {
		out.Data["timeline"] = line
	}
}

// pannsScore reports a sigmoid output: finite and in 0..1.
func pannsScore(v float64) bool {
	return !math.IsNaN(v) && v >= 0 && v <= 1
}

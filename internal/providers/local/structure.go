package local

import (
	"context"
	"errors"
	"sort"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	songformer "github.com/angels-you/air/services/songformer/client"
	"github.com/angels-you/air/services/structure"
)

// NewStructure is a provider over any service that speaks the common
// structure interface (services/structure): the sections of the track.
// name is the provider, spec the audio the service gets, rec the service
// and ready its readiness probe.
func NewStructure(name string, cfg ServiceConfig, spec audio.Spec, rec structure.Recognizer, ready func(ctx context.Context) error) *Service {
	return &Service{
		name: name, cfg: cfg, verified: true,
		caps: []models.Capability{models.CapabilityStructure},
		spec: spec,
		ping: ready,
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			res, err := rec.Structure(ctx, f.Path)
			if err != nil {
				return nil, structureFailure(ctx, err)
			}

			return structureOutput(res), nil
		},
	}
}

// NewSongFormer is the songformer service (services/songformer): the
// sections of the track (intro, verse, pre, chorus, bridge, instrumental,
// outro, silence) from the SongFormer model. It reads 24 kHz mono and
// needs no stems.
func NewSongFormer(cfg ServiceConfig) *Service {
	c := songformer.New(cfg.URL)
	c.APIKey = cfg.APIKey
	if cfg.Timeout > 0 {
		c.HTTP.Timeout = cfg.Timeout
	}

	return NewStructure(songformer.Provider, cfg, audio.Spec{Codec: "wav", SampleRate: 24000, Channels: 1}, c, func(ctx context.Context) error {
		_, err := c.Ready(ctx)
		return err
	})
}

// structureFailure maps a client error to a provider error.
func structureFailure(ctx context.Context, err error) error {
	var e *structure.Error
	if errors.As(err, &e) {
		return Failure(e.Status, e.Code, e.Message)
	}

	if errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return Failure(0, "timeout", err.Error())
	}

	return Failure(0, "", err.Error())
}

// structureOutput maps an answer of the common interface. Times are
// seconds of the uploaded file. The features have the names the allinone
// adapter gives the same things.
func structureOutput(r *structure.Result) *Output {
	out := &Output{
		Model:     r.Model,
		Version:   r.Version,
		ElapsedMS: r.ProcessingMS,
		Features:  map[string]any{},
		Data:      map[string]any{},
	}

	if r.Duration > 0 {
		d := r.Duration
		out.AudioSeconds = &d
	}
	if r.Device != "" {
		out.Data["device"] = r.Device
	}

	var list []any
	var sequence []string
	length := map[string]float64{}
	count := map[string]int{}
	runs := map[string]int{}
	var span float64
	var firstChorus *float64
	scored := false

	for _, s := range structure.Clean(r.Segments) {
		item := map[string]any{"start": round3(s.Start), "end": round3(s.End), "label": s.Label}
		if s.Confidence != nil {
			item["confidence"] = *s.Confidence
			scored = true
		}
		list = append(list, item)

		// neighbours with one label are one part of the song cut in two
		if len(sequence) == 0 || sequence[len(sequence)-1] != s.Label {
			runs[s.Label]++
		}

		sequence = append(sequence, s.Label)
		length[s.Label] += s.End - s.Start
		count[s.Label]++
		span += s.End - s.Start

		if s.Label == structure.Chorus && firstChorus == nil {
			start := round3(s.Start)
			firstChorus = &start
		}
	}

	if len(list) == 0 {
		out.Partial = true
		out.Warnings = append(out.Warnings, "no sections detected")
		return out
	}

	out.Data["structure"] = list
	out.Data["section_sequence"] = sequence
	if scored {
		out.Data["section_confidence_type"] = "model_score"
	}

	f := out.Features
	f["sections_count"] = len(list)
	f["chorus_count"] = runs[structure.Chorus]
	f["verse_count"] = runs[structure.Verse]
	if firstChorus != nil {
		f["first_chorus_start"] = *firstChorus
	}

	// share of the track every kind of section takes
	shares := map[string]any{}
	counts := map[string]any{}
	labels := make([]string, 0, len(length))
	for label := range length {
		labels = append(labels, label)
	}
	sort.Strings(labels)

	for _, label := range labels {
		shares[label] = round3(length[label] / span)
		counts[label] = count[label]
	}
	f["section_shares"] = shares
	f["section_counts"] = counts

	return out
}

package local

import (
	"context"
	"errors"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/models/section"
	allinone "github.com/angels-you/air/services/allinone/client"
	"github.com/angels-you/air/services/structure"
)

// NewAllInOne is the allinone service (services/allinone): beats,
// downbeats, bars and the sections of the track (intro, verse, chorus,
// bridge, instrumental, solo, break, outro) from the All-In-One model.
//
// The model reads the four htdemucs stems of the track. When demucs ran
// in this job with that model its stems are uploaded and the service
// skips the separation, most of its time; otherwise the service gets the
// full 44.1 kHz stereo file and separates it itself.
func NewAllInOne(cfg ServiceConfig) *Service {
	c := allinone.New(cfg.URL)
	c.APIKey = cfg.APIKey
	if cfg.Timeout > 0 {
		c.HTTP.Timeout = cfg.Timeout
	}

	return &Service{
		name: "allinone", cfg: cfg, verified: true,
		caps:  []models.Capability{models.CapabilityStructure, models.CapabilityTempo},
		spec:  audio.WAV44Stereo,
		after: []string{"demucs"},
		ping: func(ctx context.Context) error {
			_, err := c.Ready(ctx)
			return err
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			var warnings []string

			if stems, ok := allInOneStems(req); ok {
				res, err := c.AnalyzeStems(ctx, stems)
				if err == nil {
					return allInOneOutput(res), nil
				}

				// the stems are a shortcut: without them the full file still works
				var e *allinone.Error
				if ctx.Err() != nil || !errors.As(err, &e) || e.Status == 429 || e.Status == 503 {
					return nil, allInOneFailure(ctx, err)
				}
				warnings = append(warnings, "demucs stems refused, separated again: "+providers.Cut(e.Message, 120))
			}

			res, err := c.AnalyzeFile(ctx, f.Path)
			if err != nil {
				return nil, allInOneFailure(ctx, err)
			}

			out := allInOneOutput(res)
			out.Warnings = append(warnings, out.Warnings...)

			return out, nil
		},
	}
}

// allInOneStems are the four stems of demucs in this job, only when they
// come from htdemucs: the model was trained on the stems of that one.
func allInOneStems(req *providers.Request) (allinone.Stems, bool) {
	var stems allinone.Stems
	if req == nil || req.Results == nil {
		return stems, false
	}

	r := req.Results.Useful("demucs")
	if r == nil || r.Model != "htdemucs" {
		return stems, false
	}

	stems.Bass = req.Results.Artifact("demucs", "bass")
	stems.Drums = req.Results.Artifact("demucs", "drums")
	stems.Other = req.Results.Artifact("demucs", "other")
	stems.Vocals = req.Results.Artifact("demucs", "vocals")

	return stems, stems.Bass != "" && stems.Drums != "" && stems.Other != "" && stems.Vocals != ""
}

// allInOneFailure maps a client error to a provider error.
func allInOneFailure(ctx context.Context, err error) error {
	var e *allinone.Error
	if errors.As(err, &e) {
		return Failure(e.Status, e.Code, e.Message)
	}

	if errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return Failure(0, "timeout", err.Error())
	}

	return Failure(0, "", err.Error())
}

// allInOneOutput maps the answer of the service. Times are seconds of
// the uploaded file. Section confidence is the mean softmax probability
// of the label over the section: a model score, not a calibrated one.
func allInOneOutput(r *allinone.Result) *Output {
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
	if r.Separator != "" {
		out.Data["separator"] = r.Separator
	}

	allInOneBeats(out, r)
	allInOneSections(out, r)

	if len(r.Beats) == 0 && len(r.Segments) == 0 {
		out.Partial = true
	}

	return out
}

// allInOneBeats fills the tempo, beats, downbeats and the meter.
func allInOneBeats(out *Output, r *allinone.Result) {
	f := out.Features

	beats := allInOneFinite(r.Beats)
	downbeats := allInOneFinite(r.Downbeats)

	if len(beats) > 0 {
		out.Data["beats"] = allInOneList(beats)
		f["beats_count"] = len(beats)
	} else {
		out.Warnings = append(out.Warnings, "no beats detected")
	}
	if len(downbeats) > 0 {
		out.Data["downbeats"] = allInOneList(downbeats)
		f["downbeats_count"] = len(downbeats)
	}

	// the model reads the tempo as the most frequent beat interval in whole bpm
	if r.BPM != nil && *r.BPM > 0 && !math.IsInf(*r.BPM, 0) && !math.IsNaN(*r.BPM) {
		f["bpm"] = *r.BPM
	}

	// the median interval is finer than whole bpm, the spread tells a drifting tempo
	if len(beats) >= 3 {
		gaps := make([]float64, 0, len(beats)-1)
		for i := 1; i < len(beats); i++ {
			if g := beats[i] - beats[i-1]; g > 0 {
				gaps = append(gaps, g)
			}
		}

		if med := allInOneMedian(gaps); med > 0 {
			f["bpm_median"] = allInOneRound2(60 / med)

			var sum float64
			for _, g := range gaps {
				sum += (g - med) * (g - med)
			}
			f["beat_interval_ms"] = allInOneRound2(med * 1000)
			f["beat_interval_std_ms"] = allInOneRound2(math.Sqrt(sum/float64(len(gaps))) * 1000)
		}
	}

	if r.BeatStrength != nil {
		f["beat_strength"] = *r.BeatStrength
	}
	if r.DownbeatStrength != nil {
		f["downbeat_strength"] = *r.DownbeatStrength
	}

	// the meter: beats in every complete bar. The decoder of the model
	// only knows bars of 3 and 4 beats, so this is 3/4 or 4/4 and nothing else.
	bars := map[int]int{}
	total, size, open := 0, 0, false
	for _, p := range r.BeatPositions {
		if p == 1 {
			if open {
				bars[size]++
				total++
			}
			open, size = true, 0
		}
		size++
	}

	if total > 0 {
		best := 0
		for n, c := range bars {
			if c > bars[best] || (c == bars[best] && n > best) {
				best = n
			}
		}

		f["bars_count"] = total
		if best == 3 || best == 4 {
			f["beats_per_bar"] = best
			f["time_signature"] = strconv.Itoa(best) + "/4"
			f["time_signature_share"] = round3(float64(bars[best]) / float64(total))
		}
	}
}

// allInOneSections fills the structure and what it says about the song.
func allInOneSections(out *Output, r *allinone.Result) {
	f := out.Features
	downbeats := allInOneFinite(r.Downbeats)

	var items, sections []any
	var sequence []string
	length := map[section.Type]float64{}
	count := map[section.Type]int{}
	runs := map[section.Type]int{}
	var span float64
	var firstChorus *float64

	for _, s := range allInOneClean(r.Segments) {
		// the names of the model become section types here, after the clean
		label := structure.Type(s.Label)

		item := map[string]any{"start": round3(s.Start), "end": round3(s.End), "label": string(label)}
		if s.Confidence != nil {
			item["confidence"] = *s.Confidence
		}
		items = append(items, item)

		// the same section with what the typed structure has no place for
		more := map[string]any{"start": round3(s.Start), "end": round3(s.End), "label": string(label), "duration": round3(s.End - s.Start)}
		if s.Confidence != nil {
			more["confidence"] = *s.Confidence
		}
		if s.Boundary != nil {
			more["boundary"] = *s.Boundary
		}
		if n := allInOneWithin(downbeats, s.Start, s.End); len(downbeats) > 0 {
			more["bars"] = n
		}
		sections = append(sections, more)

		// neighbours with one label are one part of the song cut in two
		if len(sequence) == 0 || sequence[len(sequence)-1] != string(label) {
			runs[label]++
		}

		sequence = append(sequence, string(label))
		count[label]++

		length[label] += s.End - s.Start
		span += s.End - s.Start

		if label == section.Chorus && firstChorus == nil {
			start := round3(s.Start)
			firstChorus = &start
		}
	}

	if len(items) == 0 {
		out.Warnings = append(out.Warnings, "no sections detected")
		return
	}

	out.Data["structure"] = items
	out.Data["sections"] = sections
	out.Data["section_sequence"] = sequence
	out.Data["section_confidence_type"] = "mean_softmax_probability"

	f["sections_count"] = len(items)
	f["chorus_count"] = runs[section.Chorus]
	f["verse_count"] = runs[section.Verse]
	if firstChorus != nil {
		f["first_chorus_start"] = *firstChorus
	}

	// share of the track every kind of section takes
	shares := map[string]any{}
	counts := map[string]any{}
	for label, n := range count {
		counts[string(label)] = n
		if span > 0 {
			shares[string(label)] = round3(length[label] / span)
		}
	}
	f["section_shares"] = shares
	f["section_counts"] = counts
}

// allInOneClean drops broken sections and gives the slivers to their
// neighbours. The boundary decoder of the model nearly always leaves a
// section of a few frames at the very start and end of the file (often
// with the labels "start" and "end"); under half a second is no part of
// a song. Longer "start" and "end" sections, real silence, are kept.
func allInOneClean(list []allinone.Segment) []allinone.Segment {
	const sliver = 0.5

	out := make([]allinone.Segment, 0, len(list))
	lead := math.NaN() // start of the slivers waiting for the next section

	for _, s := range list {
		s.Label = strings.ToLower(strings.TrimSpace(s.Label))
		if s.Label == "" || math.IsNaN(s.Start) || math.IsNaN(s.End) || math.IsInf(s.Start, 0) || math.IsInf(s.End, 0) || !(s.End > s.Start) {
			continue
		}

		if s.End-s.Start < sliver {
			if len(out) > 0 {
				out[len(out)-1].End = s.End
			} else if math.IsNaN(lead) {
				lead = s.Start
			}
			continue
		}

		if !math.IsNaN(lead) {
			s.Start, s.Boundary = lead, nil
			lead = math.NaN()
		}
		out = append(out, s)
	}

	return out
}

// allInOneFinite drops NaN and Inf.
func allInOneFinite(list []float64) []float64 {
	out := make([]float64, 0, len(list))
	for _, v := range list {
		if !math.IsNaN(v) && !math.IsInf(v, 0) {
			out = append(out, v)
		}
	}

	return out
}

// allInOneList is the list as parse reads it.
func allInOneList(list []float64) []any {
	out := make([]any, len(list))
	for i, v := range list {
		out[i] = round3(v)
	}

	return out
}

// allInOneWithin counts the sorted times in [start, end).
func allInOneWithin(times []float64, start, end float64) int {
	return sort.SearchFloat64s(times, end) - sort.SearchFloat64s(times, start)
}

// allInOneMedian of the list, 0 when empty.
func allInOneMedian(list []float64) float64 {
	if len(list) == 0 {
		return 0
	}

	s := append([]float64(nil), list...)
	sort.Float64s(s)

	if n := len(s); n%2 == 0 {
		return (s[n/2-1] + s[n/2]) / 2
	}

	return s[len(s)/2]
}

// allInOneRound2 rounds to hundredths.
func allInOneRound2(v float64) float64 {
	return math.Round(v*100) / 100
}

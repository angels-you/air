package local

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	basicpitch "github.com/angels-you/air/services/basicpitch/client"
)

// NewBasicPitch is the basicpitch service (services/basicpitch): the
// notes of the track from Spotify Basic Pitch. Features carry only the
// aggregated values; the note list and the MIDI file are written into
// the artifacts folder of the job.
func NewBasicPitch(cfg ServiceConfig) *Service {
	c := basicpitch.New(cfg.URL)
	c.APIKey = cfg.APIKey
	if cfg.Timeout > 0 {
		c.HTTP.Timeout = cfg.Timeout
	}

	return &Service{
		name: "basicpitch", cfg: cfg, verified: true,
		caps: []models.Capability{models.CapabilityHarmony},
		spec: audio.WAV22Mono,
		ping: func(ctx context.Context) error {
			return c.Ready(ctx)
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			res, err := c.TranscribeFile(ctx, f.Path, basicpitch.Options{Bends: true})
			if err != nil {
				return nil, basicPitchFailure(ctx, err)
			}

			out := basicPitchOutput(res)
			basicPitchFiles(out, res, filepath.Join(req.Dir, "artifacts"), f.Spec.Start)

			return out, nil
		},
	}
}

// basicPitchFailure maps a client error to a provider error.
func basicPitchFailure(ctx context.Context, err error) error {
	var e *basicpitch.Error
	if errors.As(err, &e) {
		return Failure(e.Status, e.Code, e.Message)
	}

	if errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return Failure(0, "timeout", err.Error())
	}

	return Failure(0, "", err.Error())
}

// basicPitchOutput maps the answer of the service: aggregated values of
// the notes only. The notes are a transcription of the whole mix (drums
// and noise can make false notes), so everything here is an estimate
// from the transcribed notes, not a measurement of the audio.
func basicPitchOutput(r *basicpitch.Result) *Output {
	out := &Output{
		Model:     r.Model,
		Version:   r.Version,
		ElapsedMS: r.ElapsedMS,
		Features:  map[string]any{},
		Data:      map[string]any{},
	}

	if r.Duration > 0 {
		d := r.Duration
		out.AudioSeconds = &d
	}

	s := r.Stats
	f := out.Features

	f["note_count"] = s.NoteCount
	if s.NoteCount == 0 {
		out.Warnings = append(out.Warnings, "no notes detected")
	}

	basicPitchSet(f, "notes_per_second", s.NotesPerSecond)
	basicPitchSet(f, "pitch_mean_midi", s.PitchMean)
	basicPitchSet(f, "pitch_median_midi", s.PitchMedian)
	basicPitchSet(f, "pitch_std_semitones", s.PitchStd)
	basicPitchSet(f, "pitch_mean_weighted_midi", s.PitchMeanWeighted)
	basicPitchSet(f, "note_duration_mean", s.NoteDurationMean)
	basicPitchSet(f, "note_duration_median", s.NoteDurationMedian)
	basicPitchSet(f, "amplitude_mean", s.AmplitudeMean)
	basicPitchSet(f, "polyphony_mean", s.PolyphonyMean)
	basicPitchSet(f, "note_coverage", s.NoteCoverage)
	basicPitchSet(f, "pitch_bend_share", s.PitchBendShare)
	basicPitchSet(f, "pitch_bend_range_mean_semitones", s.PitchBendRangeMean)

	if s.PitchMinMIDI != nil && s.PitchMaxMIDI != nil {
		f["pitch_min_midi"] = *s.PitchMinMIDI
		f["pitch_max_midi"] = *s.PitchMaxMIDI
		f["pitch_range_semitones"] = *s.PitchMaxMIDI - *s.PitchMinMIDI
	}
	if s.PitchMinNote != nil && s.PitchMaxNote != nil {
		f["pitch_min_note"] = *s.PitchMinNote
		f["pitch_max_note"] = *s.PitchMaxNote
	}
	if s.PolyphonyMax != nil {
		f["polyphony_max"] = *s.PolyphonyMax
	}

	// the histogram by the name of the pitch class, only when all 12 are there
	if h := basicPitchHistogram(s.PitchClassHistogram, r.PitchClasses); h != nil {
		f["pitch_class_histogram"] = h
		if len(s.PitchClassTop) > 0 {
			f["pitch_class_top"] = s.PitchClassTop
		}
	}

	if g := s.RegisterShare; g != nil && g.Low != nil && g.Mid != nil && g.High != nil {
		if basicPitchFinite(*g.Low) && basicPitchFinite(*g.Mid) && basicPitchFinite(*g.High) {
			f["register_share"] = map[string]any{"low": *g.Low, "mid": *g.Mid, "high": *g.High}
		}
	}

	// a key guessed from the notes: named so that nobody takes it for a measured key
	if k := s.KeyEstimate; k != nil && k.Key != "" && k.Scale != "" && k.Method != "" && basicPitchFinite(k.Correlation) {
		est := map[string]any{"key": k.Key, "scale": k.Scale, "correlation": k.Correlation, "method": k.Method, "score_type": "pearson_correlation"}
		if k.SecondKey != "" && basicPitchFinite(k.SecondCorrelation) {
			est["second_key"] = k.SecondKey
			est["second_scale"] = k.SecondScale
			est["second_correlation"] = k.SecondCorrelation
		}
		f["key_estimate_from_notes"] = est
	}

	// how the notes were made
	out.Data["backend"] = r.Backend
	out.Data["runtime"] = r.Runtime
	out.Data["params"] = map[string]any{
		"onset_threshold":      r.Params.OnsetThreshold,
		"frame_threshold":      r.Params.FrameThreshold,
		"minimum_note_ms":      r.Params.MinimumNoteMS,
		"melodia_trick":        r.Params.MelodiaTrick,
		"multiple_pitch_bends": r.Params.MultiplePitchBends,
	}
	out.Data["method"] = "polyphonic_note_transcription_of_the_mix"

	return out
}

// basicPitchFiles writes the note list and the MIDI file into dir and
// names them in the artifacts. offset is the start of the uploaded
// window in the track: note times of the list are seconds of the track,
// the MIDI file keeps the times of the window. A file that cannot be
// written makes the result partial, never fails it.
func basicPitchFiles(out *Output, r *basicpitch.Result, dir string, offset float64) {
	if len(r.Notes) == 0 {
		return
	}

	if err := os.MkdirAll(dir, 0o700); err != nil {
		out.Partial = true
		out.Warnings = append(out.Warnings, "artifacts folder: "+providers.Cut(err.Error(), 200))
		return
	}

	out.Artifacts = map[string]string{}

	notes := make([]basicpitch.Note, 0, len(r.Notes))
	for _, n := range r.Notes {
		if !basicPitchFinite(n.Start) || !basicPitchFinite(n.End) || !basicPitchFinite(n.Amplitude) || n.End < n.Start {
			continue
		}

		n.Start = math.Round((n.Start+offset)*1e4) / 1e4
		n.End = math.Round((n.End+offset)*1e4) / 1e4
		notes = append(notes, n)
	}

	doc := map[string]any{
		"provider":    "basicpitch",
		"model":       r.Model,
		"version":     r.Version,
		"time_unit":   "seconds_of_track",
		"pitch_unit":  "midi_note_number",
		"bends_unit":  "thirds_of_semitone_per_model_frame",
		"sample_rate": r.SampleRate,
		"count":       len(notes),
		"notes":       notes,
	}

	if b, err := json.Marshal(doc); err == nil {
		err = basicPitchWrite(filepath.Join(dir, "basicpitch_notes.json"), b)
		if err == nil {
			out.Artifacts["notes"] = filepath.Join(dir, "basicpitch_notes.json")
		} else {
			out.Partial = true
			out.Warnings = append(out.Warnings, "notes file: "+providers.Cut(err.Error(), 200))
		}
	}

	// a standard MIDI file starts with MThd
	switch {
	case len(r.MIDI) < 14 || string(r.MIDI[:4]) != "MThd":
		out.Partial = true
		out.Warnings = append(out.Warnings, "the service returned no valid MIDI file")
	default:
		if err := basicPitchWrite(filepath.Join(dir, "basicpitch.mid"), r.MIDI); err != nil {
			out.Partial = true
			out.Warnings = append(out.Warnings, "midi file: "+providers.Cut(err.Error(), 200))
			break
		}

		out.Artifacts["midi"] = filepath.Join(dir, "basicpitch.mid")
		out.Data["midi_tempo_bpm"] = 120 // a fixed grid of the file, not the tempo of the track
		if offset != 0 {
			out.Data["midi_offset"] = round3(offset)
		}
	}
}

// basicPitchWrite writes the file through a temporary one.
func basicPitchWrite(path string, data []byte) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		os.Remove(tmp)
		return err
	}

	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}

	return nil
}

// basicPitchHistogram is the 12 shares by pitch class name, nil unless complete.
func basicPitchHistogram(hist []*float64, names []string) map[string]any {
	if len(hist) != 12 || len(names) != 12 {
		return nil
	}

	out := make(map[string]any, 12)
	for i, v := range hist {
		if v == nil || !basicPitchFinite(*v) || *v < 0 || names[i] == "" {
			return nil
		}

		out[names[i]] = *v
	}

	if len(out) != 12 {
		return nil
	}

	return out
}

// basicPitchSet stores a known finite value.
func basicPitchSet(f map[string]any, key string, v *float64) {
	if v != nil && basicPitchFinite(*v) {
		f[key] = *v
	}
}

// basicPitchFinite reports a number that is not NaN or Inf.
func basicPitchFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

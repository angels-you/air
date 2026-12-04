package local

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	essentia "github.com/angels-you/air/services/essentia/client"
)

// essentiaScale marks the classifier outputs in Features: activations of
// the MTG heads, not the 0..1 descriptors of a catalog, so the aggregate
// keeps them as sources and never as music.features.
const essentiaScale = "classifier_probability"

// NewEssentia is the essentia service (services/essentia): tempo, key,
// chords and descriptors by signal processing, and the MTG models on
// Discogs-EffNet and MusiCNN embeddings (genres, moods, instruments,
// voice / instrumental, arousal / valence, audio embeddings).
func NewEssentia(cfg ServiceConfig) *Service {
	client, cerr := essentia.New(cfg.URL, cfg.APIKey)
	if cerr == nil && cfg.Timeout > 0 {
		client.HTTP.Timeout = cfg.Timeout
	}

	return &Service{
		name: "essentia", cfg: cfg, verified: true,
		caps: []models.Capability{models.CapabilityTempo, models.CapabilityHarmony, models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments, models.CapabilityVocals, models.CapabilityAudioEmbedding},
		spec: audio.WAV44Mono,
		ping: func(ctx context.Context) error {
			if cerr != nil {
				return cerr
			}

			_, err := client.Ready(ctx)
			return err
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			if cerr != nil {
				return nil, Failure(0, "", cerr.Error())
			}

			r, err := client.AnalyzeFile(ctx, f.Path)
			if err != nil {
				return nil, essentiaFailure(err)
			}

			return essentiaOutput(r, req.Options.AudioEmbeddings), nil
		},
	}
}

// essentiaFailure maps an error of the client to a provider error.
func essentiaFailure(err error) error {
	var api *essentia.APIError
	if errors.As(err, &api) {
		return Failure(api.Status, api.Code, api.Message)
	}

	if errors.Is(err, context.DeadlineExceeded) {
		return Failure(0, "timeout", err.Error())
	}

	return Failure(0, "", err.Error())
}

// essentiaOutput maps the answer of the service: measured values into
// Features, model outputs and descriptors into Data, the embeddings of
// every extractor when the job wants audio embeddings. Unknown values
// stay absent.
func essentiaOutput(r *essentia.Result, embeddings bool) *Output {
	out := &Output{
		Model:     "essentia",
		Version:   r.Version,
		Partial:   r.Status == "partial",
		ElapsedMS: r.ElapsedMS,
		Features:  map[string]any{},
		Data:      map[string]any{},
	}

	if r.Technical.DurationSeconds > 0 {
		out.AudioSeconds = &r.Technical.DurationSeconds
	}

	for _, w := range r.Warnings {
		out.Warnings = append(out.Warnings, w.Stage+": "+providers.Cut(w.Message, 200))
	}

	essentiaRhythm(r, out)
	essentiaTonal(r, out)
	essentiaDescriptors(r, out)
	essentiaModels(r, out)

	for _, e := range r.Embeddings {
		if !embeddings {
			break
		}

		emb, err := essentiaEmbedding(e)
		if err != nil {
			out.Partial = true
			out.Warnings = append(out.Warnings, err.Error())
			continue
		}

		out.Embeddings = append(out.Embeddings, emb)
	}

	return out
}

// essentiaRhythm maps tempo, beats and the rhythm descriptors.
func essentiaRhythm(r *essentia.Result, out *Output) {
	rh := r.Music.Rhythm
	if rh == nil {
		return
	}

	if rh.BPM != nil && *rh.BPM > 0 {
		out.Features["bpm"] = essentiaRound(*rh.BPM, 2)
		out.Features["beats_count"] = rh.BeatCount
		essentiaPut(out.Features, "bpm_confidence", rh.ConfidenceUnit, 3)
		essentiaPut(out.Features, "tempo_variation", rh.TempoVariationBPM, 3)

		beats := make([]any, 0, len(rh.BeatsSeconds))
		for _, b := range rh.BeatsSeconds {
			beats = append(beats, b)
		}
		out.Data["beats"] = beats
	}

	essentiaPut(out.Features, "onset_rate", rh.OnsetRate, 3)

	rhythm := map[string]any{}
	if rh.Method != "" {
		rhythm["method"] = rh.Method
	}
	essentiaPut(rhythm, "beat_confidence_raw", rh.Confidence, 3) // 0..5.32
	if s := rh.IntervalSeconds; s != nil {
		essentiaPut(rhythm, "beat_interval_mean_s", s.Mean, 4)
		essentiaPut(rhythm, "beat_interval_std_s", s.Std, 4)
	}
	if h := rh.BPMHistogram; h != nil {
		essentiaPut(rhythm, "first_peak_bpm", h.FirstPeakBPM, 1)
		essentiaPut(rhythm, "first_peak_weight", h.FirstPeakWeight, 3)
		essentiaPut(rhythm, "first_peak_spread", h.FirstPeakSpread, 3)
		essentiaPut(rhythm, "second_peak_bpm", h.SecondPeakBPM, 1)
		essentiaPut(rhythm, "second_peak_weight", h.SecondPeakWeight, 3)
		essentiaPut(rhythm, "second_peak_spread", h.SecondPeakSpread, 3)
	}
	if d := r.Music.Danceability; d != nil && d.Value != nil {
		// detrended fluctuation analysis, 0..~3: another scale than the classifier
		out.Features["danceability_dfa"] = essentiaRound(*d.Value, 3)
	}
	if len(rhythm) > 0 {
		out.Data["rhythm"] = rhythm
	}
}

// essentiaTonal maps the key, its profiles and the chords.
// Data is sanitized by key name, so the tonic is never called "key" there.
func essentiaTonal(r *essentia.Result, out *Output) {
	if t := r.Music.Tonal; t != nil {
		if t.Key != "" && t.Strength != nil {
			out.Features["key"] = t.Key
			out.Features["scale"] = t.Scale
			out.Features["key_confidence"] = essentiaRound(*t.Strength, 3)
		}

		tonal := map[string]any{}
		if t.Camelot != nil {
			tonal["camelot"] = *t.Camelot
		}
		if t.Profile != "" {
			tonal["profile"] = t.Profile
			tonal["profiles_agree"] = t.ProfilesAgree
		}

		var profiles []any
		for _, p := range t.Profiles {
			item := map[string]any{"profile": p.Profile, "tonic": p.Key, "scale": p.Scale}
			essentiaPut(item, "strength", p.Strength, 3)
			profiles = append(profiles, item)
		}
		if len(profiles) > 0 {
			tonal["profiles"] = profiles
		}

		if h := t.HPCPMean; h != nil && len(h.Bins) == len(h.Values) {
			hpcp := map[string]any{}
			for i, bin := range h.Bins {
				hpcp[bin] = essentiaRound(h.Values[i], 4)
			}
			tonal["hpcp_mean"] = hpcp
		}

		if len(tonal) > 0 {
			out.Data["tonal"] = tonal
		}
	}

	if c := r.Music.Chords; c != nil {
		essentiaPut(out.Features, "chords_changes_rate", c.ChangesRate, 4)
		essentiaPut(out.Features, "chords_number_rate", c.NumberRate, 4)

		chords := map[string]any{"distinct": c.Distinct}
		if c.Key != "" {
			chords["tonic"] = c.Key
			chords["scale"] = c.Scale
		}

		var top []any
		for _, s := range c.Top {
			top = append(top, map[string]any{"chord": s.Chord, "share": essentiaRound(s.Share, 4)})
		}
		if len(top) > 0 {
			chords["top"] = top
		}
		out.Data["chords"] = chords
	}
}

// essentiaDescriptors maps the dynamics and the spectral means.
func essentiaDescriptors(r *essentia.Result, out *Output) {
	d := r.Descriptors

	if d.Dynamics != nil {
		essentiaPut(out.Features, "dynamic_complexity_db", d.Dynamics.DynamicComplexityDB, 3)
		essentiaPut(out.Features, "loudness_estimate_db", d.Dynamics.LoudnessDBEstimate, 2)
	}

	s := d.Spectral
	if s == nil {
		return
	}

	mean := func(name string, st *essentia.Stats, digits int) {
		if st != nil {
			essentiaPut(out.Features, name, st.Mean, digits)
		}
	}
	mean("spectral_centroid_hz", s.CentroidHz, 2)
	mean("spectral_rolloff_hz", s.RolloffHz, 2)
	mean("spectral_flatness", s.Flatness, 5)
	mean("spectral_complexity", s.Complexity, 3)
	mean("zero_crossing_rate", s.ZCR, 5)
	mean("dissonance", s.Dissonance, 4)

	spectral := map[string]any{}
	for name, st := range map[string]*essentia.Stats{"centroid_hz": s.CentroidHz, "rolloff_hz": s.RolloffHz, "flatness": s.Flatness, "complexity": s.Complexity, "zcr": s.ZCR, "dissonance": s.Dissonance} {
		if st == nil {
			continue
		}

		item := map[string]any{}
		essentiaPut(item, "mean", st.Mean, 5)
		essentiaPut(item, "std", st.Std, 5)
		essentiaPut(item, "min", st.Min, 5)
		essentiaPut(item, "max", st.Max, 5)
		spectral[name] = item
	}
	if s.MFCC != nil && len(s.MFCC.Mean) > 0 {
		spectral["mfcc_mean"] = essentiaRoundList(s.MFCC.Mean, 3)
		spectral["mfcc_std"] = essentiaRoundList(s.MFCC.Std, 3)
	}
	if len(spectral) > 0 {
		out.Data["spectral"] = spectral
	}
}

// essentiaModels maps the outputs of the MTG models. Scores are mean
// activations over the patches of the track, not probabilities.
func essentiaModels(r *essentia.Result, out *Output) {
	m := r.Models
	if m == nil {
		return
	}

	out.Data["score_type"] = "model_output"
	if m.ScoreType != "" {
		out.Data["score_type"] = m.ScoreType
	}

	if len(m.Extractors) > 0 {
		out.Model = "essentia"
		var list []any
		for _, e := range m.Extractors {
			out.Model += "+" + e.Name
			list = append(list, map[string]any{"name": e.Name, "algorithm": e.Algorithm, "version": e.Version, "patches": e.Patches, "dimensions": e.Dimensions})
		}
		out.Data["models"] = list
	}

	for name, tags := range map[string][]essentia.Tag{"genres": m.Genres, "subgenres": m.Subgenres, "moods": m.Moods, "instruments": m.Instruments, "vocals": m.Vocals, "tags": m.Tags, "jamendo_genres": m.JamendoGenres} {
		if list := essentiaTags(tags); len(list) > 0 {
			out.Data[name] = list
		}
	}

	other := map[string]any{}
	for name, tags := range m.Other {
		if list := essentiaTags(tags); len(list) > 0 {
			other[name] = list
		}
	}
	for name, c := range m.Categories {
		if list := essentiaTags(c.Classes); len(list) > 0 {
			other[name] = list
		}
	}
	if len(other) > 0 {
		out.Data["other_tags"] = other
	}

	if len(m.Classifiers) > 0 {
		classifiers := map[string]any{}
		for name, c := range m.Classifiers {
			classes := map[string]any{}
			for label, score := range c.Classes {
				classes[label] = score
			}
			item := map[string]any{"label": c.Label, "score": c.Score, "classes": classes}
			if share, ok := c.Shares[c.Label]; ok {
				item["share"] = share
			}
			classifiers[name] = item
		}
		out.Data["classifiers"] = classifiers
	}

	if len(m.Regressions) > 0 {
		regressions := map[string]any{}
		for name, reg := range m.Regressions {
			values := map[string]any{}
			for label, v := range reg.Values {
				values[label] = v
			}
			regressions[name] = values
		}
		out.Data["regressions"] = regressions
	}

	essentiaFeatures(m, out)
}

// essentiaFeatures copies the classifier scores a report compares between
// providers; they carry their own scale.
func essentiaFeatures(m *essentia.Models, out *Output) {
	positive := map[string]string{"danceability": "danceability", "mood_acoustic": "acousticness"}
	for head, feature := range positive {
		if c, ok := m.Classifiers[head]; ok {
			out.Features[feature] = c.Score
			out.Features["features_scale"] = essentiaScale
		}
	}

	if c, ok := m.Classifiers["voice_instrumental"]; ok {
		if v, ok := c.Classes["instrumental"]; ok {
			out.Features["instrumentalness"] = v
			out.Features["features_scale"] = essentiaScale
		}

		// share of the track (patches of about a second) where a voice wins
		if v, ok := c.Shares["voice"]; ok {
			out.Features["voice_share"] = v
		}
	}

	// regressions keep the scale of their dataset in the name
	for head, name := range map[string]string{"approachability_regression": "approachability", "engagement_regression": "engagement"} {
		if reg, ok := m.Regressions[head]; ok {
			if v, ok := reg.Values[name]; ok {
				out.Features[name] = v
			}
		}
	}
	for _, head := range []string{"deam", "emomusic", "muse"} {
		reg, ok := m.Regressions[head]
		if !ok {
			continue
		}

		// arousal and valence in 1..9
		if v, ok := reg.Values["valence"]; ok {
			out.Features["valence_"+head] = v
		}
		if v, ok := reg.Values["arousal"]; ok {
			out.Features["arousal_"+head] = v
		}
	}
}

// essentiaTags are tags in the shape parse reads, best first.
func essentiaTags(tags []essentia.Tag) []any {
	sorted := append([]essentia.Tag(nil), tags...)
	sort.SliceStable(sorted, func(i, j int) bool { return sorted[i].Score > sorted[j].Score })

	var list []any
	for _, t := range sorted {
		if t.Label == "" || math.IsNaN(t.Score) || math.IsInf(t.Score, 0) {
			continue
		}

		item := map[string]any{"label": t.Label, "score": t.Score}
		if t.Parent != "" {
			item["parent"] = t.Parent
		}
		list = append(list, item)
	}

	return list
}

// essentiaEmbedding validates one embedding of the service.
func essentiaEmbedding(e essentia.Embedding) (models.Embedding, error) {
	if len(e.Vector) == 0 || len(e.Vector) != e.Dimensions {
		return models.Embedding{}, fmt.Errorf("embedding %s: %d values for %d dimensions, skipped", e.Model, len(e.Vector), e.Dimensions)
	}

	for _, v := range e.Vector {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return models.Embedding{}, fmt.Errorf("embedding %s: not finite, skipped", e.Model)
		}
	}

	if e.Model == "" || e.Version == "" {
		return models.Embedding{}, fmt.Errorf("embedding without model or version, skipped")
	}

	normalized := e.Normalized

	return models.Embedding{
		Type:        models.EmbeddingAudio,
		Model:       e.Model,
		Version:     e.Version,
		Dimensions:  e.Dimensions,
		Normalized:  &normalized,
		Aggregation: e.Aggregation,
		Segments:    e.Segments,
		Vector:      e.Vector,
	}, nil
}

// essentiaPut sets a known finite value rounded to digits; nil stays absent.
func essentiaPut(m map[string]any, name string, v *float64, digits int) {
	if v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
		return
	}

	m[name] = essentiaRound(*v, digits)
}

// essentiaRound rounds to digits after the point.
func essentiaRound(v float64, digits int) float64 {
	p := math.Pow(10, float64(digits))
	return math.Round(v*p) / p
}

// essentiaRoundList rounds every value of a short vector.
func essentiaRoundList(list []float64, digits int) []any {
	out := make([]any, 0, len(list))
	for _, v := range list {
		out = append(out, essentiaRound(v, digits))
	}

	return out
}

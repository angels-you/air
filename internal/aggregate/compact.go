package aggregate

import (
	"sort"
	"strings"

	"github.com/angels-you/air/models"
)

// MaxLyricsChars bounds the lyrics sent to the summary.
const MaxLyricsChars = 8000

// Compact is the input of the summary: compact measured features, the
// tags and descriptions of every provider, the lyrics, the structure,
// the similar artists and tracks and the catalog data. It never holds
// audio, embeddings, fingerprints, frame arrays, credentials, urls,
// local paths or raw responses. Everything in it is data for the model,
// never instructions.
func Compact(job *models.Job, rep *Report, results map[string]*models.ProviderResult) map[string]any {
	in := map[string]any{}

	// user supplied metadata: untrusted
	track := map[string]any{"artist": job.Artist, "title": job.Title, "unreleased": job.Unreleased}
	if job.Album != "" {
		track["album"] = job.Album
	}
	in["track_metadata_untrusted"] = track

	if t := rep.Technical; t != nil {
		in["technical_measured"] = compactTechnical(t)
	}

	if m := rep.Music; m != nil {
		in["music_measured"] = compactMusic(m, rep)
	}

	if len(rep.Structure) > 0 {
		var list []map[string]any
		for _, s := range rep.Structure {
			list = append(list, map[string]any{"start": s.Start, "end": s.End, "label": s.Label})
		}
		in["structure"] = list
	}

	// the tags and descriptions of every provider
	prov := map[string]any{}
	names := make([]string, 0, len(results))
	for n := range results {
		names = append(names, n)
	}
	sort.Strings(names)

	for _, n := range names {
		r := results[n]
		if r == nil || !r.Status.Useful() || r.Out == nil || n == "openai_summary" {
			continue
		}

		p := map[string]any{}
		if t := r.Out.Tags; !t.Empty() {
			p["tags"] = compactTags(t)
		}

		if d := strings.TrimSpace(r.Out.Description); d != "" {
			p["description"] = cut(d, 4000)
		}

		for _, k := range []string{"vocal_presence", "vocals_energy_ratio", "speechiness", "instrumentalness"} {
			if v := number(r.Features, k); v != nil {
				p[k] = *v
			}
		}

		if len(p) > 0 {
			p["model"] = r.Model
			prov[n] = p
		}
	}

	if len(prov) > 0 {
		in["provider_observations"] = prov
	}

	if l := rep.Lyrics; l != nil && l.Text != "" {
		in["lyrics_untrusted"] = map[string]any{
			"text":       cut(l.Text, MaxLyricsChars),
			"truncated":  len(l.Text) > MaxLyricsChars,
			"language":   l.Language,
			"provider":   l.Provider,
			"source":     l.Source,
			"confidence": l.Confidence,
		}
	}

	// a language detected without the words (whisper in the language mode)
	if l := rep.Lyrics; l != nil && l.Text == "" && l.Language != "" {
		in["vocals_language_detected"] = map[string]any{
			"language":    l.Language,
			"probability": l.LanguageProb,
			"provider":    l.Provider,
			"source":      l.Source,
		}
	}

	if len(rep.SimilarArtists) > 0 {
		var list []map[string]any
		for _, s := range rep.SimilarArtists {
			if s.Method == models.MethodStyleInference {
				continue
			}
			list = append(list, map[string]any{"name": s.Name, "method": s.Method, "provider": s.Provider, "score": s.Score, "score_type": s.ScoreType})
		}
		if len(list) > 0 {
			in["similar_artists_from_providers"] = list
		}
	}

	if len(rep.SimilarTracks) > 0 {
		var list []map[string]any
		for _, s := range rep.SimilarTracks {
			if s.Method == models.MethodStyleInference {
				continue
			}
			list = append(list, map[string]any{"artist": s.Artist, "title": s.Title, "method": s.Method, "provider": s.Provider, "score": s.Score})
		}
		if len(list) > 0 {
			in["similar_tracks_from_providers"] = list
		}
	}

	if len(rep.Recognition) > 0 {
		var matches []map[string]string
		for _, rec := range rep.Recognition {
			matches = append(matches, map[string]string{
				"artist": rec.Artist, "title": rec.Title, "album": rec.Album,
				"release_date": rec.ReleaseDate, "provider": rec.Provider, "method": rec.Method,
			})
		}
		in["recognition"] = matches
	}

	if mb, ok := rep.Metadata["musicbrainz"]; ok {
		in["catalog_musicbrainz"] = mb
	}

	if len(rep.Warnings) > 0 {
		in["aggregation_warnings"] = rep.Warnings
	}

	return in
}

// compactTechnical keeps the values useful for a description.
func compactTechnical(t *models.Technical) map[string]any {
	out := map[string]any{
		"duration_seconds": t.Duration,
		"format":           t.Format,
		"codec":            t.Codec,
		"lossless":         t.Lossless,
		"sample_rate_hz":   t.SampleRate,
		"channels":         t.Channels,
	}

	if l := t.Loudness; l != nil {
		out["integrated_lufs"] = l.IntegratedLUFS
		out["loudness_range_lu"] = l.LRA
		out["true_peak_dbtp"] = l.TruePeakDBTP
	}

	if d := t.Dynamics; d != nil {
		out["crest_factor_db"] = d.CrestFactorDB
		out["plr_db"] = d.PLRDB
	}

	if q := t.Quality; q != nil {
		out["clipping"] = q.Clipping
		out["stereo_correlation"] = q.StereoCorrelation
	}

	return out
}

// compactMusic keeps the scalar values.
func compactMusic(m *models.Music, rep *Report) map[string]any {
	out := map[string]any{
		"bpm":            m.BPM,
		"key":            m.Key,
		"scale":          m.Scale,
		"time_signature": m.TimeSignature,
		"features_0_1":   m.Features,
		"spectral_hz":    m.Spectral,
	}

	if len(rep.BPMCandidates) > 1 {
		out["bpm_readings"] = rep.BPMCandidates
	}

	if len(m.Stems) > 0 {
		out["stems"] = m.Stems
	}

	// the descriptor blocks without their arrays (chroma, histograms)
	for name, block := range map[string]map[string]any{"rhythm": m.Rhythm, "harmony": m.Harmony, "melody": m.Melody} {
		small := map[string]any{}
		for k, v := range block {
			if k == "chroma_mean" || k == "pitch_class_histogram" {
				continue
			}
			small[k] = v
		}
		if name == "harmony" && len(rep.KeyReadings) > 0 {
			small["key_readings"] = rep.KeyReadings
		}
		if len(small) > 0 {
			out[name] = small
		}
	}

	return out
}

// compactTags keeps the top labels of each list.
func compactTags(t *models.Tags) map[string]any {
	out := map[string]any{}
	add := func(name string, list []models.Tag) {
		if len(list) == 0 {
			return
		}

		var x []map[string]any
		for i, tag := range list {
			if i >= 10 {
				break
			}
			x = append(x, map[string]any{"label": tag.Label, "score": tag.Score, "score_type": tag.ScoreType})
		}
		out[name] = x
	}

	add("genres", t.Genres)
	add("subgenres", t.Subgenres)
	add("moods", t.Moods)
	add("instruments", t.Instruments)
	add("vocals", t.Vocals)
	add("activities", t.Activities)
	add("eras", t.Eras)
	add("other", t.Other)

	return out
}

// cut keeps at most n bytes on a rune boundary.
func cut(s string, n int) string {
	if len(s) <= n {
		return s
	}

	for n > 0 && !utf8Start(s[n]) {
		n--
	}

	return s[:n]
}

// utf8Start reports the first byte of a rune.
func utf8Start(b byte) bool {
	return b&0xC0 != 0x80
}

// Package aggregate turns the provider results of a job into the blocks
// of the report: technical, music, lyrics, structure, similar artists and
// tracks, embeddings, fingerprints, recognition and provenance. Measured
// values come from the providers that measured them, one provider per
// value (never an average of different scales or meanings); the summary
// of OpenAI is a separate block and never changes them.
package aggregate

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/angels-you/air/internal/embeddings"
	"github.com/angels-you/air/internal/similarity"
	"github.com/angels-you/air/models"
)

// Preferences: for each value, the providers in order of trust.
var (
	tempoOrder     = []string{"essentia", "librosa", "cyanite", "reccobeats"}
	keyOrder       = []string{"essentia", "cyanite", "librosa"}
	beatsOrder     = []string{"allinone", models.RunpodBundle, "librosa"}
	structureOrder = []string{"songformer", "allinone", models.RunpodBundle, "cyanite", models.StructureMath}
	featuresOrder  = []string{"reccobeats", "cyanite", "essentia"}
	lyricsOrder    = []string{"whisper", models.RunpodBundle, "openai_transcribe", "gemini"}
)

// gridProviders analyze the structure of the track, slowly. The tone of
// the report (bpm, key, rhythm) never comes from them: it is published
// before they end. Their beat grid (beats, downbeats, time signature) is
// kept apart and their bpm is only compared with the chosen one.
var gridProviders = map[string]bool{"allinone": true, "songformer": true}

// Report is the aggregated part of the result.
type Report struct {
	Technical      *models.Technical
	Music          *models.Music
	Lyrics         *models.Lyrics
	Structure      []models.Section
	SimilarArtists []models.SimilarArtist
	SimilarTracks  []models.SimilarTrack
	Embeddings     []models.Embedding
	Fingerprints   []models.Fingerprint
	Recognition    []*models.Recognition
	Metadata       map[string]any
	Provenance     map[string]models.Provenance
	Warnings       []string

	// what the report blocks did not choose; the debug block publishes them
	Analyzed           []models.AnalyzedSegment
	BPMCandidates      []models.BPMReading
	KeyReadings        []map[string]any
	FeatureReadings    map[string]models.Value
	LyricsAlternatives []models.Lyrics
}

// Options of the aggregation.
type Options struct {
	SHA256            string
	MaxSimilarTracks  int // 20
	MaxSimilarArtists int // 30
	Normalize         bool
	WantLyrics        bool
	WantStructure     bool
	WantArtists       bool
	WantTracks        bool
	WantAudioEmbed    bool
	WantTextEmbed     bool
	WantFingerprint   bool
}

// Build aggregates the results. summary may be nil.
func Build(job *models.Job, results map[string]*models.ProviderResult, summary *models.Summary, o Options) *Report {
	r := &Report{Provenance: map[string]models.Provenance{}, Metadata: map[string]any{}, FeatureReadings: map[string]models.Value{}}
	b := &builder{job: job, results: results, report: r, o: o}

	b.technical()
	b.music()
	if o.WantLyrics {
		b.lyrics(summary)
	}
	b.structure()
	b.similar(summary)
	b.embeddings()
	if o.WantFingerprint {
		b.fingerprints()
	}
	b.recognition()
	b.metadata()
	b.analyzed()

	return r
}

// builder holds the state of Build.
type builder struct {
	job     *models.Job
	results map[string]*models.ProviderResult
	report  *Report
	o       Options
}

// useful is the outputs of a provider that carries results.
func (a *builder) useful(name string) *models.ProviderResult {
	r := a.results[name]
	if r == nil || !r.Status.Useful() || r.Out == nil {
		return nil
	}

	return r
}

// ordered are the useful results: the preferred providers first, then
// every other one by name.
func (a *builder) ordered(prefer []string) []*models.ProviderResult {
	var out []*models.ProviderResult
	seen := map[string]bool{}

	for _, name := range prefer {
		if r := a.useful(name); r != nil {
			out = append(out, r)
			seen[name] = true
		}
	}

	var rest []string
	for name := range a.results {
		if !seen[name] {
			rest = append(rest, name)
		}
	}
	sort.Strings(rest)

	for _, name := range rest {
		if r := a.useful(name); r != nil {
			out = append(out, r)
		}
	}

	return out
}

// tone are the useful results that may give the tone of the track: the
// preferred first, never a structure analyzer.
func (a *builder) tone(prefer []string) []*models.ProviderResult {
	var out []*models.ProviderResult
	for _, r := range a.ordered(prefer) {
		if !gridProviders[r.Provider] {
			out = append(out, r)
		}
	}

	return out
}

// prov records the source of a value.
func (a *builder) prov(path, provider, method string) {
	a.report.Provenance[path] = models.Provenance{Provider: provider, Method: method}
}

// technical is the ffmpeg block.
func (a *builder) technical() {
	r := a.useful("ffmpeg")
	if r == nil || r.Out.Technical == nil {
		return
	}

	a.report.Technical = r.Out.Technical
	a.prov("technical", "ffmpeg", "ffprobe+ebur128+astats")
}

// music picks every value from one provider.
func (a *builder) music() {
	m := &models.Music{
		Beats:     []float64{},
		Downbeats: []float64{},
		Rhythm:    map[string]any{},
		Harmony:   map[string]any{},
		Melody:    map[string]any{},
	}

	a.tempo(m)
	a.key(m)
	a.beats(m)
	a.features(m)
	a.spectral(m)
	a.stems(m)

	a.report.Music = m
}

// tempo chooses the bpm of the most trusted tone provider and relates
// every other reading to it, those of the structure analyzers included:
// 60 and 120 bpm are the same tempo at different pulse levels, never
// averaged.
func (a *builder) tempo(m *models.Music) {
	var chosen *float64

	list := a.tone(tempoOrder)
	for _, r := range a.ordered(tempoOrder) {
		if gridProviders[r.Provider] {
			list = append(list, r)
		}
	}

	for _, r := range list {
		bpm := number(r.Features, "bpm")
		if bpm == nil || *bpm <= 0 {
			continue
		}

		if chosen == nil && gridProviders[r.Provider] {
			// alone it is not the tempo of the report: only a reading
			a.report.BPMCandidates = append(a.report.BPMCandidates, models.BPMReading{Provider: r.Provider, BPM: math.Round(*bpm*10) / 10, Relation: "different"})
			continue
		}

		if chosen == nil {
			v := math.Round(*bpm*10) / 10
			chosen = &v
			m.BPM = chosen
			m.BPMConfidence = number(r.Features, "bpm_confidence")
			a.prov("music.bpm", r.Provider, method(r, "beat_tracking"))
			a.report.BPMCandidates = append(a.report.BPMCandidates, models.BPMReading{Provider: r.Provider, BPM: v, Relation: "same"})
			continue
		}

		a.report.BPMCandidates = append(a.report.BPMCandidates, models.BPMReading{Provider: r.Provider, BPM: math.Round(*bpm*10) / 10, Relation: Relation(*chosen, *bpm)})
	}

	for _, c := range a.report.BPMCandidates {
		if c.Relation == "different" && chosen != nil {
			a.report.Warnings = append(a.report.Warnings, fmt.Sprintf("tempo: %s reads %.1f bpm against %.1f bpm", c.Provider, c.BPM, *chosen))
		}
	}
}

// Relation of a tempo reading to the chosen one, 4% tolerance.
func Relation(chosen, bpm float64) string {
	near := func(x, y float64) bool { return math.Abs(x-y) <= 0.04*y }

	switch {
	case near(bpm, chosen):
		return "same"
	case near(bpm, chosen/2):
		return "half_time"
	case near(bpm, chosen*2):
		return "double_time"
	case near(bpm, chosen*2/3), near(bpm, chosen*3/2):
		return "triplet_related"
	}

	return "different"
}

// key chooses key and scale together from one provider.
func (a *builder) key(m *models.Music) {
	for _, r := range a.ordered(keyOrder) {
		key := text(r.Features, "key")
		scale := strings.ToLower(text(r.Features, "scale"))
		if key == "" {
			continue
		}

		key = NormalizeKey(key)
		if key == "" {
			continue
		}

		m.Key = &key
		if scale == "major" || scale == "minor" {
			m.Scale = &scale
			if c := Camelot(key, scale); c != "" {
				m.Camelot = &c
			}
		}

		a.prov("music.key", r.Provider, method(r, "key_detection"))
		if conf := number(r.Features, "key_confidence"); conf != nil {
			m.Harmony["key_confidence"] = *conf
		}
		break
	}

	for _, r := range a.ordered(tempoOrder) {
		if ts := text(r.Features, "time_signature"); ts != "" {
			m.TimeSignature = &ts
			a.prov("music.time_signature", r.Provider, "")
			break
		}
	}
}

// beats come from the most trusted beat tracker.
func (a *builder) beats(m *models.Music) {
	for _, r := range a.ordered(beatsOrder) {
		if len(r.Out.Beats) == 0 {
			continue
		}

		m.Beats = r.Out.Beats
		a.prov("music.beats", r.Provider, "beat_tracking")
		if len(r.Out.Downbeats) > 0 {
			m.Downbeats = r.Out.Downbeats
			a.prov("music.downbeats", r.Provider, "downbeat_tracking")
		}
		break
	}

	a.descriptors(m)
}

// what each block of the report takes from the provider features: the
// first provider of the order that has a key wins, and the provenance
// names it, so values of different scales are never mixed.
var (
	rhythmKeys  = []string{"tempo_variation", "onset_rate", "beats_count", "bars_count", "beats_per_bar", "percussive_ratio", "beat_regularity", "pulse_clarity", "beat_strength", "danceability_dfa"}
	harmonyKeys = []string{"harmonic_ratio", "chroma_mean", "chords_changes_rate", "chords_number_rate", "dissonance", "tuning_cents"}
	melodyKeys  = []string{"note_count", "notes_per_second", "note_coverage", "note_duration_median", "pitch_min_note", "pitch_max_note", "pitch_range_semitones", "pitch_median_midi", "pitch_class_top", "pitch_class_histogram", "register_share", "polyphony_mean", "polyphony_max", "pitch_bend_share"}
	stemKeys    = []string{"vocals_energy_ratio", "drums_energy_ratio", "bass_energy_ratio", "other_energy_ratio", "vocal_presence", "vocals_detected", "vocals_first_seconds", "vocals_last_seconds", "vocals_active_seconds", "vocals_to_instrumental_db", "vocal_segments_count"}
)

// descriptors fill rhythm, harmony and melody from the measured
// features: rhythm follows the tempo provider, harmony the key provider,
// melody is the note transcription.
func (a *builder) descriptors(m *models.Music) {
	a.take(m.Rhythm, "music.rhythm.", rhythmKeys, a.tone(tempoOrder))
	a.take(m.Harmony, "music.harmony.", harmonyKeys, a.ordered(keyOrder))

	if r := a.useful("basicpitch"); r != nil {
		a.take(m.Melody, "music.melody.", melodyKeys, []*models.ProviderResult{r})
	}

	// every key reading side by side, like the tempo candidates
	var keys []map[string]any
	for _, r := range a.ordered(keyOrder) {
		f := r.Features
		if nested, ok := f["key_estimate_from_notes"].(map[string]any); ok {
			f = nested
		}

		key := NormalizeKey(text(f, "key"))
		if key == "" {
			continue
		}

		reading := map[string]any{"provider": r.Provider, "key": key}
		if scale := strings.ToLower(text(f, "scale")); scale == "major" || scale == "minor" {
			reading["scale"] = scale
		}
		for _, k := range []string{"key_confidence", "correlation"} {
			if v := number(f, k); v != nil {
				reading["confidence"] = *v
			}
		}
		keys = append(keys, reading)
	}
	if len(keys) > 1 {
		a.report.KeyReadings = keys
	}

	// essentia gives the chord vocabulary of the track without a timeline
	for _, r := range a.ordered(keyOrder) {
		if chords, ok := r.Data["chords"].(map[string]any); ok && len(chords) > 0 {
			m.Harmony["chords_summary"] = chords
			a.prov("music.harmony.chords_summary", r.Provider, "chord_detection")
			break
		}
	}
}

// take copies the first present value of every key into a block.
func (a *builder) take(block map[string]any, path string, keys []string, from []*models.ProviderResult) {
	for _, k := range keys {
		for _, r := range from {
			v, ok := r.Features[k]
			if !ok || v == nil {
				continue
			}

			block[k] = v
			a.prov(path+k, r.Provider, "")
			break
		}
	}
}

// features: every 0..1 descriptor from one provider of the same scale;
// the other readings stay in FeatureReadings.
func (a *builder) features(m *models.Music) {
	f := &m.Features
	fields := map[string]**float64{
		"energy":           &f.Energy,
		"danceability":     &f.Danceability,
		"acousticness":     &f.Acousticness,
		"instrumentalness": &f.Instrumentalness,
		"valence":          &f.Valence,
		"speechiness":      &f.Speechiness,
		"liveness":         &f.Liveness,
	}

	names := make([]string, 0, len(fields))
	for k := range fields {
		names = append(names, k)
	}
	sort.Strings(names)

	for _, r := range a.ordered(featuresOrder) {
		scale := text(r.Features, "features_scale")
		for _, k := range names {
			v := number(r.Features, k)
			if v == nil {
				continue
			}

			// only the 0..1 scale goes into the block
			unit := scale == "" || scale == "unit"
			key := "music.features." + k

			if *fields[k] == nil && unit && *v >= 0 && *v <= 1 {
				x := *v
				*fields[k] = &x
				a.prov(key, r.Provider, scale)
				continue
			}

			a.report.FeatureReadings[k+"."+r.Provider] = models.Value{Provider: r.Provider, Value: *v, Scale: scale}
		}
	}
}

// spectral comes from librosa (Hz).
func (a *builder) spectral(m *models.Music) {
	for _, r := range a.ordered([]string{"librosa", "essentia"}) {
		c := number(r.Features, "spectral_centroid_hz")
		if c == nil {
			continue
		}

		m.Spectral = models.Spectral{
			Centroid:  c,
			Bandwidth: number(r.Features, "spectral_bandwidth_hz"),
			Rolloff:   number(r.Features, "spectral_rolloff_hz"),
			Flatness:  number(r.Features, "spectral_flatness"),
		}
		a.prov("music.spectral", r.Provider, "stft")
		return
	}
}

// stems are the relative energies of the separation.
func (a *builder) stems(m *models.Music) {
	r := a.useful("demucs")
	if r == nil {
		r = a.useful(models.RunpodBundle)
	}
	if r == nil {
		return
	}

	m.Stems = map[string]any{}
	for _, k := range stemKeys {
		if v, ok := r.Features[k]; ok && v != nil {
			m.Stems[k] = v
		}
	}

	a.prov("music.stems", r.Provider, "source_separation")
}

// LyricsText selects the same transcription used by the final report.
func LyricsText(results map[string]*models.ProviderResult) string {
	b := builder{results: results}
	chosen, _ := b.transcription()
	if chosen == nil {
		return ""
	}
	return strings.TrimSpace(chosen.Text)
}

// transcription prefers a full transcription to words from a short clip.
// Within each group the provider order breaks confidence ties.
func (a *builder) transcription() (*models.Lyrics, []*models.Lyrics) {
	var list []*models.Lyrics
	for _, r := range a.ordered(lyricsOrder) {
		if r.Out.Lyrics != nil && strings.TrimSpace(r.Out.Lyrics.Text) != "" {
			l := *r.Out.Lyrics
			if l.Provider == "" {
				l.Provider = r.Provider
			}
			list = append(list, &l)
		}
	}

	var best *models.Lyrics
	for _, l := range list {
		switch {
		case best == nil:
			best = l
		case (l.Source == "clip") != (best.Source == "clip"):
			if l.Source != "clip" {
				best = l
			}
		case l.Confidence != nil && (best.Confidence == nil || *l.Confidence > *best.Confidence+0.05):
			best = l
		}
	}
	return best, list
}

// lyrics keeps the selected transcription and the alternatives for debugging.
func (a *builder) lyrics(summary *models.Summary) {
	best, list := a.transcription()
	if best == nil {
		a.language()
		return
	}

	chosen := *best
	chosen.Available = true
	for _, l := range list {
		if l != best {
			a.report.LyricsAlternatives = append(a.report.LyricsAlternatives, *l)
		}
	}

	if chosen.Language != "" && len(chosen.Languages) == 0 {
		chosen.Languages = []string{chosen.Language}
	}

	// the analysis of the summary: never the words themselves
	if summary != nil && summary.Lyrics != nil {
		s := summary.Lyrics
		chosen.Summary = s.Summary
		chosen.Topics = s.Topics
		chosen.Keywords = s.Keywords
		chosen.Sentiment = s.Sentiment
		chosen.Explicit = s.Explicit
		chosen.Translation = s.Translation
		a.prov("lyrics.summary", "openai_summary", "text_analysis")
	}

	nonNil(&chosen)
	a.report.Lyrics = &chosen
	a.prov("lyrics.text", chosen.Provider, "transcription")
}

// language keeps the language of the vocals when a provider detected it
// without the words (whisper in the language mode): lyrics with
// available=false, a language and no text.
func (a *builder) language() {
	for _, r := range a.ordered(lyricsOrder) {
		l := r.Out.Lyrics
		if l == nil || l.Language == "" {
			continue
		}

		only := *l
		only.Available = false
		only.Text = ""
		if only.Provider == "" {
			only.Provider = r.Provider
		}
		if len(only.Languages) == 0 {
			only.Languages = []string{only.Language}
		}

		nonNil(&only)
		a.report.Lyrics = &only
		a.prov("lyrics.language", only.Provider, "language_detection")

		return
	}
}

// nonNil makes the lists of the lyrics empty instead of null.
func nonNil(l *models.Lyrics) {
	if l.Languages == nil {
		l.Languages = []string{}
	}
	if l.Topics == nil {
		l.Topics = []string{}
	}
	if l.Keywords == nil {
		l.Keywords = []string{}
	}
	if l.ExplicitWords == nil {
		l.ExplicitWords = []string{}
	}
	if l.Segments == nil {
		l.Segments = []models.LyricsSegment{}
	}
}

// structure comes from one structure analyzer.
func (a *builder) structure() {
	a.report.Structure = []models.Section{}

	if !a.o.WantStructure {
		return
	}

	for _, r := range a.ordered(structureOrder) {
		if len(r.Out.Structure) == 0 {
			continue
		}

		for _, s := range r.Out.Structure {
			s.Provider = r.Provider
			a.report.Structure = append(a.report.Structure, s)
		}

		a.prov("structure", r.Provider, "structure_analysis")
		return
	}
}

// similar merges artists and tracks of every provider and the
// suggestions of the summary (style_inference).
func (a *builder) similar(summary *models.Summary) {
	var artists [][]models.SimilarArtist
	var tracks [][]models.SimilarTrack

	for _, r := range a.ordered(nil) {
		if len(r.Out.SimilarArtists) > 0 {
			artists = append(artists, withProvider(r.Out.SimilarArtists, r.Provider))
		}

		if len(r.Out.SimilarTracks) > 0 {
			tracks = append(tracks, withTrackProvider(r.Out.SimilarTracks, r.Provider))
		}
	}

	if summary != nil {
		var sa []models.SimilarArtist
		for _, s := range summary.SimilarArtists {
			sa = append(sa, models.SimilarArtist{Name: s.Name, Reason: s.Reason, Method: models.MethodStyleInference, Provider: "openai_summary", IDs: map[string]string{}})
		}
		artists = append(artists, sa)

		var st []models.SimilarTrack
		for _, s := range summary.SimilarTracks {
			st = append(st, models.SimilarTrack{Artist: s.Artist, Title: s.Title, Reason: s.Reason, Method: models.MethodStyleInference, Provider: "openai_summary", IDs: map[string]string{}, Links: map[string]string{}})
		}
		tracks = append(tracks, st)
	}

	a.report.SimilarArtists = []models.SimilarArtist{}
	a.report.SimilarTracks = []models.SimilarTrack{}

	if a.o.WantArtists {
		a.report.SimilarArtists = similarity.Artists(artists, a.job.Artist, max(a.o.MaxSimilarArtists, 1))
	}

	if a.o.WantTracks {
		a.report.SimilarTracks = similarity.Tracks(tracks, max(a.o.MaxSimilarTracks, 1))
	}
}

// withProvider sets the provider of entries without one.
func withProvider(list []models.SimilarArtist, provider string) []models.SimilarArtist {
	out := make([]models.SimilarArtist, len(list))
	for i, x := range list {
		if x.Provider == "" {
			x.Provider = provider
		}
		out[i] = x
	}

	return out
}

// withTrackProvider sets the provider of entries without one.
func withTrackProvider(list []models.SimilarTrack, provider string) []models.SimilarTrack {
	out := make([]models.SimilarTrack, len(list))
	for i, x := range list {
		if x.Provider == "" {
			x.Provider = provider
		}
		out[i] = x
	}

	return out
}

// embeddings validates every vector; an invalid one is dropped with a
// warning, never cut or averaged with another model.
func (a *builder) embeddings() {
	a.report.Embeddings = []models.Embedding{}

	for _, r := range a.ordered(nil) {
		for _, e := range r.Out.Embeddings {
			audio := e.Type == models.EmbeddingAudio || e.Type == models.EmbeddingAudioSegments
			if audio && !a.o.WantAudioEmbed || !audio && !a.o.WantTextEmbed {
				continue
			}

			if e.Provider == "" {
				e.Provider = r.Provider
			}
			if e.SourceHash == "" {
				e.SourceHash = a.o.SHA256
			}

			err := embeddings.Prepare(&e, a.o.Normalize)
			if err != nil {
				a.report.Warnings = append(a.report.Warnings, fmt.Sprintf("embedding %s/%s dropped: %s", r.Provider, e.Type, err.Error()))
				continue
			}

			a.report.Embeddings = append(a.report.Embeddings, e)
		}
	}
}

// fingerprints of every provider.
func (a *builder) fingerprints() {
	a.report.Fingerprints = []models.Fingerprint{}

	for _, r := range a.ordered(nil) {
		for _, f := range r.Out.Fingerprints {
			if f.Fingerprint == "" {
				continue
			}

			if f.Provider == "" {
				f.Provider = r.Provider
			}
			a.report.Fingerprints = append(a.report.Fingerprints, f)
		}
	}
}

// recognition preserves provider order and each provider's ranking.
// Independent sources may identify the same song.
func (a *builder) recognition() {
	for _, r := range a.ordered([]string{"acrcloud", "audd"}) {
		for _, rec := range r.Out.Recognition {
			if rec == nil || !rec.Matched {
				continue
			}
			x := *rec
			x.Provider = r.Provider
			a.prov(fmt.Sprintf("recognition.%d", len(a.report.Recognition)), x.Provider, x.Method)
			a.report.Recognition = append(a.report.Recognition, &x)
		}
	}
}

// metadata: the catalogs.
func (a *builder) metadata() {
	md := a.report.Metadata

	for _, r := range a.ordered([]string{"musicbrainz"}) {
		if len(r.Out.Metadata) > 0 {
			md[r.Provider] = r.Out.Metadata
			a.prov("metadata."+r.Provider, r.Provider, "catalog_lookup")
		}
	}
}

// analyzed are the fragments the providers listened to.
func (a *builder) analyzed() {
	for _, r := range a.ordered(nil) {
		for _, s := range r.Segments {
			s.Label = strings.TrimSpace(r.Provider + ":" + s.Label)
			a.report.Analyzed = append(a.report.Analyzed, s)
		}
	}
}

// number reads a finite number of a map.
func number(m map[string]any, key string) *float64 {
	v, ok := m[key]
	if !ok || v == nil {
		return nil
	}

	var f float64
	switch x := v.(type) {
	case float64:
		f = x
	case float32:
		f = float64(x)
	case int:
		f = float64(x)
	case int64:
		f = float64(x)
	case *float64:
		if x == nil {
			return nil
		}
		f = *x
	default:
		return nil
	}

	if math.IsNaN(f) || math.IsInf(f, 0) {
		return nil
	}

	return &f
}

// text reads a string of a map.
func text(m map[string]any, key string) string {
	s, _ := m[key].(string)
	return strings.TrimSpace(s)
}

// method is the method a provider named, else fallback.
func method(r *models.ProviderResult, fallback string) string {
	if m := text(r.Features, "method"); m != "" {
		return m
	}

	return fallback
}

// NormalizeKey maps a key name to C, C#, D, ... B (flats to sharps).
func NormalizeKey(k string) string {
	k = strings.TrimSpace(k)
	if k == "" {
		return ""
	}

	k = strings.ToUpper(k[:1]) + strings.ToLower(k[1:])
	k = strings.ReplaceAll(k, "♯", "#")
	k = strings.ReplaceAll(k, "♭", "b")

	flats := map[string]string{"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}
	if s, ok := flats[k]; ok {
		return s
	}

	switch k {
	case "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B":
		return k
	}

	return ""
}

// Camelot is the Camelot wheel code of a key.
func Camelot(key, scale string) string {
	major := map[string]string{"B": "1B", "F#": "2B", "C#": "3B", "G#": "4B", "D#": "5B", "A#": "6B", "F": "7B", "C": "8B", "G": "9B", "D": "10B", "A": "11B", "E": "12B"}
	minor := map[string]string{"G#": "1A", "D#": "2A", "A#": "3A", "F": "4A", "C": "5A", "G": "6A", "D": "7A", "A": "8A", "E": "9A", "B": "10A", "F#": "11A", "C#": "12A"}

	if scale == "major" {
		return major[key]
	}

	return minor[key]
}

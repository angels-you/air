package local

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	essentia "github.com/angels-you/air/services/essentia/client"
)

// essentiaResult decodes the fixture the way the client does.
func essentiaResult(t *testing.T) *essentia.Result {
	t.Helper()

	var r essentia.Result
	err := json.Unmarshal([]byte(essentiaAnswer), &r)
	if err != nil {
		t.Fatal(err)
	}

	return &r
}

// essentiaFile is a prepared file to upload.
func essentiaFile(t *testing.T) *audio.File {
	t.Helper()

	path := filepath.Join(t.TempDir(), "audio_44100_mono.wav")
	os.WriteFile(path, []byte("RIFF-not-really"), 0o600)

	return &audio.File{Path: path, Spec: audio.WAV44Mono, Duration: 213.3}
}

// TestEssentiaOutput maps a real answer of the service (track
// non-ai-female-vocal: beats cut to eight, tag lists to five, vectors
// rounded).
func TestEssentiaOutput(t *testing.T) {
	r := essentiaResult(t)
	out := essentiaOutput(r, true)

	if out.Model != "essentia+discogs-effnet-bs64-1+msd-musicnn-1" || out.Version != "2.1-beta6-dev" || out.Partial || out.ElapsedMS != r.ElapsedMS || len(out.Warnings) != 0 {
		t.Fatalf("%+v", out)
	}

	if out.AudioSeconds == nil || math.Abs(*out.AudioSeconds-213.333) > 0.01 {
		t.Fatal("audio seconds", out.AudioSeconds)
	}

	// what the aggregate reads
	f := out.Features
	if f["bpm"] != 108.0 || f["key"] != "C#" || f["scale"] != "minor" || f["beats_count"] != 382 {
		t.Fatal(f)
	}

	for _, k := range []string{"bpm_confidence", "key_confidence", "danceability", "acousticness", "instrumentalness", "approachability", "engagement"} {
		v, ok := f[k].(float64)
		if !ok || v < 0 || v > 1 {
			t.Fatal(k, f[k])
		}
	}

	for _, k := range []string{"tempo_variation", "onset_rate", "spectral_centroid_hz", "spectral_rolloff_hz", "spectral_flatness", "zero_crossing_rate", "dynamic_complexity_db", "danceability_dfa", "chords_changes_rate"} {
		v, ok := f[k].(float64)
		if !ok || v <= 0 {
			t.Fatal(k, f[k])
		}
	}

	// classifier outputs never pass for the 0..1 descriptors of a catalog
	if f["features_scale"] != essentiaScale {
		t.Fatal(f["features_scale"])
	}

	// arousal and valence keep the 1..9 scale of their dataset in the name
	for _, k := range []string{"valence_deam", "arousal_deam", "valence_emomusic", "arousal_muse"} {
		v, ok := f[k].(float64)
		if !ok || v < 1 || v > 9 {
			t.Fatal(k, f[k])
		}
	}
	if _, ok := f["valence"]; ok {
		t.Fatal("valence of another scale in features")
	}

	// tags in the shape parse reads, best first
	if out.Data["score_type"] != "model_output" {
		t.Fatal(out.Data["score_type"])
	}

	for _, name := range []string{"genres", "subgenres", "moods", "instruments", "vocals", "tags", "jamendo_genres"} {
		list, _ := out.Data[name].([]any)
		if len(list) == 0 {
			t.Fatal("no tags of", name)
		}

		last := 2.0
		for _, item := range list {
			m := item.(map[string]any)
			score := m["score"].(float64)
			if m["label"] == "" || score > last || score < 0 || score > 1 {
				t.Fatal(name, m)
			}
			last = score
		}
	}

	style := out.Data["subgenres"].([]any)[0].(map[string]any)
	if style["label"] != "House" || style["parent"] != "Electronic" {
		t.Fatal(style)
	}

	voice := out.Data["vocals"].([]any)[0].(map[string]any)
	if voice["label"] != "voice" {
		t.Fatal(voice)
	}

	// no demographics: nothing about the gender of a voice anywhere
	raw, _ := json.Marshal(out.Data)
	low := strings.ToLower(string(raw))
	if strings.Contains(low, "female") || strings.Contains(low, "gender") || strings.Contains(low, "\"male") {
		t.Fatal("gendered label in data")
	}

	classifiers := out.Data["classifiers"].(map[string]any)
	happy := classifiers["mood_happy"].(map[string]any)
	if happy["label"] != "happy" || len(happy["classes"].(map[string]any)) != 2 {
		t.Fatal(happy)
	}

	if out.Data["regressions"].(map[string]any)["deam"].(map[string]any)["valence"] == nil {
		t.Fatal(out.Data["regressions"])
	}

	if len(out.Data["beats"].([]any)) != 8 {
		t.Fatal(out.Data["beats"])
	}

	// the embeddings of both extractors, unit length
	if len(out.Embeddings) != 2 {
		t.Fatal(len(out.Embeddings))
	}

	want := map[string]int{"discogs-effnet-bs64-1": 1280, "msd-musicnn-1": 200}
	for _, e := range out.Embeddings {
		if e.Type != models.EmbeddingAudio || e.Dimensions != want[e.Model] || len(e.Vector) != e.Dimensions || len(e.Version) != 12 || e.Normalized == nil || !*e.Normalized || e.Aggregation != "mean_pooling" || e.Segments == 0 {
			t.Fatalf("%s %d %s", e.Model, e.Dimensions, e.Version)
		}

		var norm float64
		for _, v := range e.Vector {
			norm += float64(v) * float64(v)
		}
		if math.Abs(norm-1) > 0.01 {
			t.Fatal(e.Model, norm)
		}
	}
}

// TestEssentiaParse runs the output through parse and Sanitize as
// Analyze does: typed tags and beats, nothing lost to the key filter.
func TestEssentiaParse(t *testing.T) {
	out := essentiaOutput(essentiaResult(t), true)

	r := &models.ProviderResult{Provider: "essentia"}
	r.Data = providers.Sanitize(dropLarge(out.Data))
	parse(r, out, "essentia", "sha", 0)

	tags := r.Out.Tags
	if tags == nil || len(tags.Genres) == 0 || len(tags.Subgenres) == 0 || len(tags.Moods) == 0 || len(tags.Instruments) == 0 || len(tags.Vocals) != 2 || len(tags.Other) == 0 {
		t.Fatalf("%+v", tags)
	}

	if tags.Genres[0].Label != "Electronic" || tags.Genres[0].ScoreType != "model_output" || tags.Genres[0].Score == nil {
		t.Fatalf("%+v", tags.Genres[0])
	}

	if len(r.Out.Beats) != 8 || r.Out.Beats[0] != 0.557 {
		t.Fatal(r.Out.Beats)
	}

	if len(r.Out.Embeddings) != 2 || r.Out.Embeddings[0].Provider != "essentia" || r.Out.Embeddings[0].SourceHash != "sha" {
		t.Fatal(len(r.Out.Embeddings))
	}

	// the tonal block survives the sanitizer: no "key" names inside
	tonal, _ := r.Data["tonal"].(map[string]any)
	profiles, _ := tonal["profiles"].([]any)
	if tonal["camelot"] != "12A" || len(profiles) != 3 || profiles[0].(map[string]any)["tonic"] != "C#" {
		t.Fatal(tonal)
	}

	chords, _ := r.Data["chords"].(map[string]any)
	if chords["tonic"] == nil || len(chords["top"].([]any)) == 0 {
		t.Fatal(chords)
	}

	if _, ok := r.Data["beats"]; ok {
		t.Fatal("beats kept in data")
	}
}

// TestEssentiaOutputPartial keeps what the service has: no models, a
// silent track, a broken embedding.
func TestEssentiaOutputPartial(t *testing.T) {
	// signal processing only
	r := essentiaResult(t)
	r.Models, r.Embeddings, r.Status = nil, nil, "partial"
	r.Warnings = []essentia.Warning{{Stage: "models", Message: "models folder not found: run download.py"}}

	out := essentiaOutput(r, true)
	if !out.Partial || out.Model != "essentia" || len(out.Embeddings) != 0 || out.Features["bpm"] != 108.0 || out.Data["genres"] != nil || out.Data["score_type"] != nil {
		t.Fatalf("%+v", out)
	}
	if _, ok := out.Features["danceability"]; ok {
		t.Fatal("classifier feature without models")
	}
	if len(out.Warnings) != 1 || !strings.Contains(out.Warnings[0], "download.py") {
		t.Fatal(out.Warnings)
	}

	// silence: unknown values are absent, never zero
	r = essentiaResult(t)
	r.Music = essentia.Music{}
	r.Descriptors = essentia.Descriptors{}
	r.Models, r.Embeddings = nil, nil

	out = essentiaOutput(r, true)
	for _, k := range []string{"bpm", "key", "bpm_confidence", "spectral_centroid_hz", "onset_rate"} {
		if _, ok := out.Features[k]; ok {
			t.Fatal(k, "of a silent track")
		}
	}
	if out.Data["beats"] != nil {
		t.Fatal(out.Data["beats"])
	}

	// a vector that does not match its dimensions or is not finite
	r = essentiaResult(t)
	r.Embeddings[0].Vector = r.Embeddings[0].Vector[:10]
	r.Embeddings[1].Vector[3] = float32(math.NaN())

	out = essentiaOutput(r, true)
	if !out.Partial || len(out.Embeddings) != 0 || len(out.Warnings) != 2 {
		t.Fatal(out.Partial, len(out.Embeddings), out.Warnings)
	}

	// a job without audio embeddings
	out = essentiaOutput(essentiaResult(t), false)
	if out.Partial || len(out.Embeddings) != 0 {
		t.Fatal(out.Partial, len(out.Embeddings))
	}
}

// TestEssentiaRun pings the readiness route, uploads the raw file with
// the token and maps the answer.
func TestEssentiaRun(t *testing.T) {
	f := essentiaFile(t)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/ready" {
			w.Write([]byte(`{"status":"ready","models":{"extractors":[{"name":"discogs-effnet-bs64-1"}]}}`))
			return
		}

		body, _ := io.ReadAll(r.Body)
		if r.URL.Path != "/v1/analyze" || string(body) != "RIFF-not-really" || r.Header.Get("Authorization") != "Bearer secret" {
			t.Error("bad upload", r.URL.Path)
		}

		w.Write([]byte(essentiaAnswer))
	}))
	defer srv.Close()

	a := NewEssentia(ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "secret"})

	err := a.ping(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	req := &providers.Request{Options: models.DefaultOptions()}
	out, err := a.run(context.Background(), req, f)
	if err != nil || out.Features["bpm"] != 108.0 || len(out.Embeddings) != 2 {
		t.Fatal(err)
	}

	req.Options.AudioEmbeddings = false
	out, err = a.run(context.Background(), req, f)
	if err != nil || len(out.Embeddings) != 0 {
		t.Fatal(err)
	}
}

// TestEssentiaErrors maps the error answers of the service.
func TestEssentiaErrors(t *testing.T) {
	f := essentiaFile(t)

	status, body := 503, `{"error":{"code":"not_ready","message":"no model loaded: models folder not found"}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(status)
		w.Write([]byte(body))
	}))
	defer srv.Close()

	a := NewEssentia(ServiceConfig{Enabled: true, URL: srv.URL})
	req := &providers.Request{Options: models.DefaultOptions()}

	// models not loaded: not ready, and a run says model unavailable
	err := a.ping(context.Background())
	if err == nil || !strings.Contains(err.Error(), "no model loaded") {
		t.Fatal(err)
	}

	cases := []struct {
		status int
		body   string
		code   string
		retry  bool
	}{
		{503, `{"error":{"code":"not_ready","message":"starting"}}`, models.CodeModelUnavailable, false},
		{429, `{"error":{"code":"busy","message":"All analysis slots occupied"}}`, models.CodeRateLimited, true},
		{422, `{"error":{"code":"too_short","message":"essentia needs at least 3 s of audio"}}`, models.CodeTooShort, false},
		{422, `{"error":{"code":"decode_failed","message":"Audio decoding or analysis failed"}}`, models.CodeInvalidAudio, false},
		{504, `{"error":{"code":"timeout","message":"Analysis exceeded deadline"}}`, models.CodeTimeout, false},
		{500, `oops`, models.CodeInternal, true},
		{200, `{"schema_version":1,"provider":"essentia","status":"complete"}`, models.CodeProviderUnavailable, true},
	}

	for _, c := range cases {
		status, body = c.status, c.body

		_, err = a.run(context.Background(), req, f)
		var perr *models.ProviderError
		if !errors.As(err, &perr) || perr.Code != c.code || perr.Retryable != c.retry {
			t.Fatalf("%d %s: %v", c.status, c.body, err)
		}
	}

	// the service is down
	srv.Close()
	_, err = a.run(context.Background(), req, f)
	var perr *models.ProviderError
	if !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable {
		t.Fatal(err)
	}

	// a bad url is reported by ping and run, never a panic
	a = NewEssentia(ServiceConfig{Enabled: true, URL: "::"})
	if a.ping(context.Background()) == nil {
		t.Fatal("ping with a bad url")
	}
	_, err = a.run(context.Background(), req, f)
	if err == nil {
		t.Fatal("run with a bad url")
	}
}

// essentiaAnswer is a real answer of the service for the track
// non-ai-female-vocal, trimmed by hand: eight beats, five tags per list,
// values rounded.
const essentiaAnswer = `{
"schema_version": 2,
"provider": "essentia",
"version": "2.1-beta6-dev",
"status": "complete",
"technical": {"analysis_sample_rate_hz":44100,"analysis_channels":1,"duration_seconds":213.3333,"source_size_bytes":18816078,"source_sha256":"c8d248906ff559238c94ab71c591af92944e71f936cb256be73af242774a0f41"},
"music": {"rhythm":{"bpm":108.0026,"confidence":3.2595,"confidence_unit":0.6127,"method":"RhythmExtractor2013/multifeature","beat_count":382,"beats_seconds":[0.557,1.115,1.683,2.241,2.798,3.355,3.913,4.47],"interval_seconds":{"mean":0.557,"std":0.0118,"min":0.5341,"max":0.6618},"tempo_variation_bpm":2.0575,"bpm_histogram":{"first_peak_bpm":108,"first_peak_weight":0.7717,"first_peak_spread":0.2054,"second_peak_bpm":101,"second_peak_weight":0.0079,"second_peak_spread":0.5714},"onset_rate":6.1172},"tonal":{"key":"C#","scale":"minor","strength":0.8037,"camelot":"12A","profile":"bgate","profiles_agree":2,"profiles":[{"profile":"edma","key":"C#","scale":"minor","strength":0.7863,"camelot":"12A"},{"profile":"bgate","key":"C#","scale":"minor","strength":0.8037,"camelot":"12A"},{"profile":"temperley","key":"E","scale":"major","strength":0.8146,"camelot":"12B"}],"hpcp_mean":{"bins":["A","A#","B","C","C#","D","D#","E","F","F#","G","G#"],"values":[0.1573,0.2255,0.3888,0.199,0.4017,0.227,0.4365,0.3068,0.1664,0.2937,0.1518,0.4371]}},"danceability":{"value":1.3723,"method":"essentia_dfa","range":"0..~3, not a 0..1 score"},"chords":{"top":[{"chord":"Abm","share":0.4411},{"chord":"C#m","share":0.1352},{"chord":"E","share":0.0975},{"chord":"F#","share":0.0914},{"chord":"B","share":0.091},{"chord":"C#","share":0.0564},{"chord":"Ebm","share":0.0372},{"chord":"Ab","share":0.015}],"distinct":17,"changes_rate":0.0736,"number_rate":0.0022,"key":"Ab","scale":"minor"}},
"descriptors": {"signal":{"mono_rms_dbfs":-14.3347,"mono_peak_dbfs":-0.3329},"dynamics":{"dynamic_complexity_db":3.6546,"loudness_db_estimate":-18.7645},"spectral":{"centroid_hz":{"mean":4412.0336,"std":1984.3224,"min":149.0234,"max":10868.0156},"rolloff_hz":{"mean":1641.3711,"std":2936.5009,"min":43.0664,"max":15331.6406},"flatness":{"mean":0.2217,"std":0.0919,"min":0.0023,"max":0.5655},"complexity":{"mean":22.9536,"std":23.0072,"min":0,"max":100},"zcr":{"mean":0.0688,"std":0.0617,"min":0.0017,"max":0.4626},"dissonance":{"mean":0.4896,"std":0.0218,"min":0.2101,"max":0.5},"mfcc":{"mean":[-672.4586,99.8866,55.5781,20.1872,13.0222,8.2429,5.0329,5.206,-4.872,0.2004,-2.592,-3.5225,-3.0072],"std":[115.7143,52.5843,41.8198,29.055,18.3782,20.9472,16.6495,14.638,12.4892,11.4544,10.7231,10.6955,9.3264]},"frame_size":4096,"hop_size":2048,"frames":4593}},
"models": {"score_type":"model_output","extractors":[{"name":"discogs-effnet-bs64-1","algorithm":"TensorflowPredictEffnetDiscogs","version":"3ed9af50d536","patches":214,"dimensions":1280},{"name":"msd-musicnn-1","algorithm":"TensorflowPredictMusiCNN","version":"cdea0722bcee","patches":142,"dimensions":200}],"genres":[{"label":"Electronic","score":0.1631},{"label":"Pop","score":0.1003},{"label":"Hip Hop","score":0.0511},{"label":"Funk / Soul","score":0.0449}],"subgenres":[{"label":"House","parent":"Electronic","score":0.1631},{"label":"Downtempo","parent":"Electronic","score":0.1551},{"label":"Synth-pop","parent":"Electronic","score":0.1227},{"label":"J-pop","parent":"Pop","score":0.1003},{"label":"Disco","parent":"Electronic","score":0.0867}],"moods":[{"label":"deep","score":0.135},{"label":"summer","score":0.1325},{"label":"happy","score":0.1206},{"label":"love","score":0.0534},{"label":"melodic","score":0.0375}],"instruments":[{"label":"synthesizer","score":0.5137},{"label":"keyboard","score":0.3153},{"label":"bass","score":0.2991},{"label":"drums","score":0.2469},{"label":"percussion","score":0.2393}],"vocals":[{"label":"voice","score":0.7628},{"label":"instrumental","score":0.2372}],"tags":[{"label":"pop","score":0.4132},{"label":"electronic","score":0.3053},{"label":"synthesizer","score":0.3048},{"label":"chillout","score":0.221},{"label":"house","score":0.1685}],"jamendo_genres":[{"label":"pop","score":0.3197},{"label":"electronic","score":0.3116},{"label":"house","score":0.227},{"label":"chillout","score":0.1977},{"label":"dance","score":0.1904}],"other":{"msd-musicnn-1_tags":[{"label":"electronic","score":0.2545},{"label":"pop","score":0.1776},{"label":"dance","score":0.1551},{"label":"soul","score":0.122},{"label":"House","score":0.0871}]},"classifiers":{"approachability_2c":{"model":"approachability_2c-discogs-effnet-1","label":"approachable","score":0.8402,"classes":{"approachable":0.8402,"not approachable":0.1598},"shares":{"approachable":0.972,"not approachable":0.028}},"danceability":{"model":"danceability-discogs-effnet-1","label":"danceable","score":0.9927,"classes":{"danceable":0.9927,"not_danceable":0.0073},"shares":{"danceable":1,"not_danceable":0}},"engagement_2c":{"model":"engagement_2c-discogs-effnet-1","label":"engaging","score":0.9176,"classes":{"engaging":0.9176,"not engaging":0.0824},"shares":{"engaging":0.9953,"not engaging":0.0047}},"mood_acoustic":{"model":"mood_acoustic-discogs-effnet-1","label":"acoustic","score":0.0288,"classes":{"acoustic":0.0288,"non_acoustic":0.9712},"shares":{"acoustic":0,"non_acoustic":1}},"mood_aggressive":{"model":"mood_aggressive-discogs-effnet-1","label":"aggressive","score":0.0045,"classes":{"aggressive":0.0045,"not_aggressive":0.9955},"shares":{"aggressive":0,"not_aggressive":1}},"mood_electronic":{"model":"mood_electronic-discogs-effnet-1","label":"electronic","score":0.952,"classes":{"electronic":0.952,"non_electronic":0.048},"shares":{"electronic":0.9766,"non_electronic":0.0234}},"mood_happy":{"model":"mood_happy-discogs-effnet-1","label":"happy","score":0.7169,"classes":{"happy":0.7169,"non_happy":0.2831},"shares":{"happy":0.8972,"non_happy":0.1028}},"mood_party":{"model":"mood_party-discogs-effnet-1","label":"party","score":0.802,"classes":{"non_party":0.198,"party":0.802},"shares":{"non_party":0.1449,"party":0.8551}},"mood_relaxed":{"model":"mood_relaxed-discogs-effnet-1","label":"relaxed","score":0.4004,"classes":{"non_relaxed":0.5996,"relaxed":0.4004},"shares":{"non_relaxed":0.7757,"relaxed":0.2243}},"mood_sad":{"model":"mood_sad-discogs-effnet-1","label":"sad","score":0.1662,"classes":{"non_sad":0.8338,"sad":0.1662},"shares":{"non_sad":0.9486,"sad":0.0514}},"timbre":{"model":"timbre-discogs-effnet-1","label":"bright","score":0.4933,"classes":{"bright":0.4933,"dark":0.5067},"shares":{"bright":0.3598,"dark":0.6402}},"voice_instrumental":{"model":"voice_instrumental-discogs-effnet-1","label":"instrumental","score":0.2372,"classes":{"instrumental":0.2372,"voice":0.7628},"shares":{"instrumental":0.1822,"voice":0.8178}}},"regressions":{"approachability_regression":{"model":"approachability_regression-discogs-effnet-1","values":{"approachability":0.7779}},"deam":{"model":"deam-msd-musicnn-2","values":{"arousal":6.0904,"valence":5.8821}},"emomusic":{"model":"emomusic-msd-musicnn-2","values":{"arousal":5.3632,"valence":5.1147}},"engagement_regression":{"model":"engagement_regression-discogs-effnet-1","values":{"engagement":0.7973}},"muse":{"model":"muse-msd-musicnn-2","values":{"arousal":4.3365,"valence":5.271}}},"categories":{"moods_mirex":{"model":"moods_mirex-msd-musicnn-1","classes":[{"label":"rollicking, cheerful, fun, sweet, amiable/good natured","score":0.4892},{"label":"humorous, silly, campy, quirky, whimsical, witty, wry","score":0.2277},{"label":"passionate, rousing, confident, boisterous, rowdy","score":0.1424},{"label":"literate, poignant, wistful, bittersweet, autumnal, brooding","score":0.1192},{"label":"aggressive, fiery, tense/anxious, intense, volatile, visceral","score":0.0215}]}}},
"embeddings": [{"type":"audio","model":"discogs-effnet-bs64-1","version":"3ed9af50d536","dimensions":1280,"normalized":true,"aggregation":"mean_pooling","segments":214,"vector":[0.001,0.005,-0.019,-0.003,0.028,0.0,0.135,0.022,0.007,-0.005,0.11,0.046,0.015,0.039,-0.011,0.029,0.008,0.011,-0.004,-0.004,0.008,-0.013,-0.002,0.002,0.014,0.115,-0.01,0.017,-0.006,0.017,0.003,0.014,-0.006,0.049,0.038,-0.012,0.002,-0.014,0.007,0.007,0.009,0.001,0.004,0.028,-0.013,0.011,-0.003,0.01,-0.008,-0.005,0.018,-0.001,-0.003,0.011,0.032,-0.006,-0.012,0.055,0.014,-0.003,-0.003,-0.014,-0.008,-0.002,0.015,0.012,0.002,0.032,-0.006,-0.007,0.013,-0.005,0.006,0.01,-0.006,0.007,-0.01,-0.004,0.001,0.0,-0.002,0.002,-0.004,0.008,0.005,0.008,0.051,-0.011,0.007,0.169,-0.012,0.018,-0.001,0.004,-0.011,0.001,0.014,-0.003,0.05,0.006,0.004,-0.013,0.006,-0.002,0.002,0.006,-0.002,-0.001,-0.0,-0.002,0.006,0.012,-0.008,0.103,0.011,0.011,-0.012,0.019,0.022,0.051,-0.01,0.004,0.001,0.001,-0.001,0.003,0.033,-0.004,0.007,0.004,-0.001,0.003,-0.011,0.003,-0.006,-0.01,0.084,0.003,0.046,-0.007,0.017,0.011,-0.009,0.025,-0.009,-0.008,0.049,0.0,0.01,0.006,-0.01,0.003,-0.001,0.135,0.009,0.027,0.003,-0.003,0.003,0.006,0.012,-0.003,-0.006,0.006,-0.003,0.017,0.006,0.013,0.006,0.005,0.036,-0.012,0.007,0.011,-0.0,-0.005,0.077,0.008,-0.003,0.005,0.052,0.01,0.012,0.005,0.004,-0.009,-0.008,0.039,0.019,0.029,-0.003,-0.01,0.003,0.02,-0.008,0.004,0.021,0.035,0.014,0.015,0.001,0.057,0.044,0.002,0.011,0.003,0.001,0.069,-0.007,0.024,-0.017,0.003,0.035,0.043,-0.01,-0.003,-0.001,-0.004,-0.002,0.021,0.069,-0.001,0.002,0.049,0.012,-0.011,-0.002,0.026,0.001,0.025,-0.002,0.005,-0.011,-0.012,-0.007,0.01,0.009,0.067,0.004,0.001,0.016,-0.001,0.005,-0.001,0.022,0.005,-0.008,-0.005,0.036,0.038,-0.001,-0.008,0.009,0.003,0.081,-0.012,0.007,0.027,0.026,-0.019,0.052,0.059,0.009,0.011,-0.003,0.02,0.008,0.021,-0.008,0.001,0.011,0.018,-0.01,-0.006,0.001,0.035,0.025,0.011,0.012,0.0,0.004,0.077,-0.005,0.114,0.02,-0.001,-0.001,0.005,0.044,-0.004,-0.008,0.015,0.006,0.005,0.001,0.004,-0.001,0.015,-0.013,0.002,0.01,0.001,0.038,-0.008,-0.001,-0.008,0.103,0.033,-0.01,0.007,-0.003,-0.002,-0.001,-0.002,0.013,-0.008,0.066,-0.002,0.007,0.001,-0.01,0.006,0.002,0.012,0.033,0.046,0.035,0.028,0.019,0.006,0.026,0.042,0.016,0.014,0.047,0.013,0.051,0.01,0.016,-0.018,-0.003,-0.001,-0.012,0.021,-0.003,-0.004,0.025,0.012,0.013,0.011,0.021,-0.003,0.018,0.008,0.149,0.001,0.031,0.023,-0.011,-0.003,0.015,0.009,-0.014,-0.005,-0.008,0.012,0.01,0.006,0.003,-0.014,0.016,0.03,-0.008,0.005,-0.01,0.003,-0.001,0.006,0.031,0.009,-0.002,-0.004,-0.019,-0.005,0.021,0.048,0.003,0.004,0.013,-0.006,-0.007,0.006,0.005,-0.009,0.027,0.012,0.058,-0.017,0.006,0.006,-0.005,-0.003,0.025,0.022,0.001,-0.009,0.02,0.001,-0.003,-0.002,-0.008,-0.012,0.014,-0.012,-0.006,-0.004,0.014,-0.003,-0.007,0.004,0.057,-0.005,0.03,0.008,0.036,0.013,0.094,0.012,0.008,0.008,0.014,0.065,-0.008,0.027,-0.003,0.009,0.003,0.0,0.067,0.006,0.01,0.003,0.03,0.001,-0.006,0.008,-0.006,0.05,0.011,0.003,-0.001,0.051,0.019,-0.008,0.013,0.052,0.005,-0.001,0.003,0.004,-0.01,0.027,0.004,-0.01,0.001,0.01,-0.014,0.014,0.004,-0.007,-0.005,0.026,0.029,-0.009,0.093,-0.006,0.003,0.101,0.003,0.053,0.012,0.034,0.004,-0.004,0.014,0.024,0.005,0.006,0.019,0.002,-0.011,0.022,0.059,0.064,-0.006,0.002,-0.004,-0.003,-0.005,0.122,0.005,0.025,0.03,0.005,-0.006,0.01,-0.004,0.003,0.032,0.001,-0.001,0.04,0.006,-0.002,0.0,-0.007,0.011,-0.008,0.009,0.018,0.007,0.005,0.004,-0.01,0.031,0.004,0.001,-0.008,0.005,-0.004,-0.01,-0.012,-0.007,-0.01,0.024,0.013,0.019,0.009,-0.008,0.02,0.021,0.016,0.007,0.003,-0.004,0.009,0.001,0.006,0.0,-0.002,-0.001,-0.003,-0.005,0.008,-0.002,0.087,0.005,0.022,0.032,0.01,0.002,0.037,-0.001,0.01,0.054,0.013,0.011,0.001,-0.01,0.008,-0.003,-0.008,-0.013,0.035,0.037,-0.002,0.007,0.0,0.009,0.0,-0.002,0.004,0.019,0.005,0.034,0.008,-0.004,0.018,-0.005,0.015,0.014,-0.005,0.006,0.012,-0.019,-0.004,0.032,0.02,0.008,0.004,0.002,-0.002,0.015,-0.014,-0.013,0.015,0.018,0.038,-0.0,0.001,0.014,-0.003,-0.004,-0.013,-0.001,-0.001,0.01,0.018,0.003,-0.008,0.0,-0.008,-0.003,-0.006,0.01,0.009,0.004,0.001,0.102,0.002,-0.0,-0.008,-0.009,0.029,0.009,-0.0,0.018,0.001,-0.005,0.018,0.001,-0.007,-0.013,0.023,0.001,-0.001,-0.0,0.01,0.044,0.004,0.0,0.018,0.001,0.007,0.008,-0.002,0.012,0.052,0.009,-0.004,0.006,-0.001,0.012,-0.003,0.001,-0.005,0.014,-0.013,-0.006,-0.003,0.001,0.016,0.049,-0.009,-0.009,-0.0,0.01,0.003,0.001,-0.001,-0.02,-0.002,0.004,-0.002,0.002,0.009,0.093,-0.003,0.013,-0.007,-0.003,0.001,0.113,0.02,0.01,0.012,0.015,-0.0,0.008,0.027,-0.007,0.01,0.003,0.001,-0.003,0.009,-0.01,0.004,0.088,-0.011,0.021,-0.005,0.0,0.013,-0.009,0.04,-0.002,0.058,-0.008,-0.005,0.013,-0.015,0.009,0.007,0.178,-0.001,-0.007,-0.002,-0.008,-0.006,0.008,0.002,0.015,-0.002,0.01,0.006,-0.004,0.118,-0.003,0.025,-0.015,-0.002,-0.005,0.008,0.004,0.07,-0.001,0.001,-0.007,0.001,-0.005,0.01,-0.005,0.003,-0.011,-0.009,0.11,0.007,-0.005,-0.017,0.01,0.017,0.014,-0.002,0.01,0.01,0.009,-0.009,0.029,0.001,-0.002,0.009,-0.004,0.012,0.013,0.01,-0.01,-0.002,0.035,-0.009,-0.008,0.046,-0.004,0.108,0.014,0.001,-0.004,-0.001,-0.004,-0.007,-0.004,0.01,0.004,0.007,-0.006,0.014,0.036,-0.002,-0.0,0.001,-0.004,-0.004,0.01,0.017,-0.011,0.035,0.006,-0.02,0.033,0.001,0.039,0.004,0.024,-0.002,0.01,0.001,0.005,-0.008,-0.004,0.04,-0.008,0.008,-0.011,0.022,-0.011,-0.01,0.005,0.001,0.085,-0.001,-0.006,0.022,-0.005,0.013,0.107,0.041,0.106,-0.003,-0.006,-0.005,-0.008,0.017,-0.0,0.009,0.022,0.005,0.084,-0.0,0.001,0.003,0.059,0.023,0.042,0.063,0.135,0.01,0.008,-0.004,-0.005,0.037,0.005,-0.002,0.039,0.002,0.029,0.0,0.022,0.001,0.01,0.013,0.008,0.013,-0.014,0.011,-0.012,0.03,-0.008,0.005,0.049,0.012,0.025,0.017,-0.013,0.117,-0.01,0.022,0.001,0.003,-0.012,-0.012,0.018,0.024,0.007,0.005,0.008,-0.006,0.001,0.013,-0.013,0.012,0.037,0.006,0.001,0.001,0.009,0.02,-0.0,-0.007,-0.002,0.049,0.007,-0.0,-0.007,0.004,0.01,0.006,0.07,0.014,-0.0,0.001,-0.006,-0.001,0.023,-0.005,0.067,0.021,0.01,-0.01,0.035,-0.001,-0.003,-0.007,-0.001,0.025,0.002,0.052,0.025,0.008,0.002,0.008,-0.002,-0.002,-0.007,-0.008,0.156,0.006,0.055,-0.003,0.069,-0.001,0.004,0.078,-0.016,-0.002,0.018,-0.01,-0.0,-0.014,-0.004,0.013,-0.005,-0.012,0.009,0.015,0.003,-0.004,0.028,0.008,0.002,-0.009,-0.009,0.011,0.011,0.028,0.048,0.015,-0.003,-0.011,0.012,0.017,-0.005,-0.013,0.074,-0.007,0.036,0.028,-0.005,0.021,0.032,0.012,0.001,0.001,0.025,-0.001,-0.0,0.033,-0.009,0.003,-0.014,0.003,0.004,0.015,0.037,0.021,-0.01,0.012,0.0,-0.012,-0.001,-0.006,0.001,0.002,-0.007,-0.008,0.009,0.01,0.068,-0.0,0.003,0.02,0.017,0.011,0.004,-0.009,0.008,-0.006,0.009,0.005,0.008,-0.0,0.0,0.047,0.019,-0.007,-0.0,-0.009,-0.007,0.003,0.007,0.031,0.001,-0.015,0.147,0.003,0.05,-0.004,0.03,0.0,0.006,-0.006,0.005,-0.004,0.001,0.02,0.033,-0.006,0.001,0.0,0.007,0.02,-0.001,-0.009,0.004,-0.001,-0.005,0.071,0.015,0.013,0.069,0.006,0.054,0.031,-0.004,-0.009,-0.012,0.041,-0.012,-0.01,-0.009,0.002,0.075,0.014,0.012,0.005,0.003,0.023,0.008,0.012,0.028,0.04,-0.002,0.022,-0.01,0.006,-0.002,0.005,0.001,-0.003,0.009,-0.001,0.018,0.011,0.018,0.011,0.0,0.026,-0.0,-0.003,0.007,-0.001,0.004,0.012,0.032,0.016,0.056,0.084,0.053,0.031,0.0,0.018,-0.007,0.008,0.041,-0.004,-0.001,0.064,-0.008,0.008,0.008,0.004,0.024,0.001,-0.011,0.013,-0.002,0.014,-0.0,0.015,0.005,0.012,0.009,-0.001,-0.001,0.021,0.025,0.083,0.033,0.006,0.017,0.002,0.003,0.012,0.002,0.056,0.064,0.009,0.031,-0.006,0.01,0.003,-0.003,0.01,0.12,0.012,0.016,0.059,0.006,-0.007,0.064,-0.008,0.002,0.006,-0.006,0.037,0.04,-0.002,-0.011,0.004,-0.002,-0.001,0.006,0.033,0.033,0.022,0.005,0.005,-0.015,0.01,0.007,0.032,0.03,-0.003,-0.015,0.018,0.068,0.0,0.002,0.007,0.167,-0.003,0.012,0.081,0.126,0.01,0.045,-0.008,-0.008,0.007,-0.011,-0.001,-0.003,0.005,0.001,0.001,0.008,-0.002,-0.005,-0.003,0.066,0.004,0.01,0.033,0.047,0.003,-0.008,0.015,-0.002,0.055,-0.002,-0.001,0.076,0.007,0.004,0.009,0.004,0.011,-0.006,0.029,0.008,0.011,0.026,0.001,0.002,0.051,0.016,0.002,0.009,0.002,0.007,0.01,0.011,0.076,0.022,0.017,0.008,-0.006,-0.009,0.042,0.028,-0.003,-0.011,0.02,-0.0,0.021,-0.008,0.011,-0.007,-0.005,0.02,-0.003,0.063,-0.007,-0.005,0.05,0.045,0.031,0.03,0.033,0.025,-0.017]},{"type":"audio","model":"msd-musicnn-1","version":"cdea0722bcee","dimensions":200,"normalized":true,"aggregation":"mean_pooling","segments":142,"vector":[0.057,-0.048,-0.061,-0.03,-0.05,0.097,0.003,0.033,-0.124,-0.001,0.109,0.102,-0.145,-0.108,-0.042,0.074,-0.035,-0.05,0.03,-0.047,0.139,0.097,0.0,-0.086,0.079,0.032,0.02,0.141,0.081,-0.107,0.068,-0.114,-0.027,-0.048,-0.005,0.039,0.041,0.162,-0.021,0.023,-0.028,-0.041,-0.032,-0.037,-0.035,-0.056,0.072,0.171,-0.102,0.019,0.083,-0.13,-0.003,-0.12,-0.008,0.008,-0.095,0.076,-0.059,-0.036,-0.069,0.023,-0.004,-0.124,-0.077,0.097,-0.022,0.081,0.088,-0.083,0.124,-0.115,-0.034,0.045,-0.122,-0.028,0.037,0.035,-0.048,0.083,-0.017,-0.062,0.089,0.042,0.033,-0.039,0.022,-0.024,0.028,0.023,-0.0,0.024,-0.073,0.086,-0.079,-0.042,-0.051,0.05,0.11,0.162,-0.005,-0.135,0.037,-0.017,-0.195,-0.022,0.005,0.027,-0.057,-0.023,-0.018,-0.059,0.128,-0.042,0.057,0.009,-0.032,-0.014,0.007,-0.003,-0.063,-0.041,-0.001,0.005,-0.02,0.002,-0.048,0.097,-0.179,0.027,0.088,0.11,0.041,-0.139,-0.006,0.048,0.032,0.077,0.024,0.018,-0.052,0.102,0.081,-0.015,-0.006,0.057,-0.115,0.02,0.11,0.095,0.132,0.068,0.015,-0.026,0.013,0.098,-0.105,0.09,0.059,0.007,0.004,-0.003,-0.051,0.015,-0.092,-0.033,-0.175,0.026,0.003,0.028,0.095,0.009,0.031,-0.01,0.012,-0.047,-0.049,0.023,0.029,-0.111,0.053,0.139,0.057,-0.099,-0.044,0.052,0.049,0.014,-0.112,-0.039,0.063,0.01,0.016,-0.046,-0.042,0.032,0.039,0.027,-0.043,0.009]}],
"warnings": [],
"timings_ms": {"chords":14,"danceability":99,"dynamics":27,"frames":821,"key":289,"models":6963,"rhythm":2678},
"elapsed_ms": 11254
}`

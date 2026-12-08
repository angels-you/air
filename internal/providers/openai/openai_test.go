package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/angels-you/air/internal/aggregate"
	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/genres"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
)

const root = "../../.."

// server answers every request with handler and records the bodies.
type server struct {
	srv    *httptest.Server
	hits   atomic.Int32
	bodies []string
	paths  []string
	ctypes []string
}

func mock(t *testing.T, handler func(w http.ResponseWriter, r *http.Request, body []byte)) *server {
	s := &server{}
	s.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.hits.Add(1)
		if r.Header.Get("Authorization") != "Bearer test-key" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		body, _ := io.ReadAll(r.Body)
		s.bodies = append(s.bodies, string(body))
		s.paths = append(s.paths, r.URL.Path)
		s.ctypes = append(s.ctypes, r.Header.Get("Content-Type"))
		handler(w, r, body)
	}))
	t.Cleanup(s.srv.Close)
	return s
}

func config(url string) Config {
	c := Config{}
	c.Defaults()
	c.APIKey, c.BaseURL, c.SummaryModel, c.Insecure, c.Attempts = "test-key", url+"/v1", "test-model", true, 1
	c.EmbeddingsDimensions = 4
	c.TranscribeEnabled = true
	return c
}

func code(err error) string {
	if e := models.AsError(err); e != nil {
		return e.Code
	}
	return ""
}

func TestConfig(t *testing.T) {
	c := Config{}
	c.Defaults()
	if errs := c.Validate(); len(errs) != 0 {
		t.Errorf("defaults: %v", errs)
	}
	if c.EmbeddingsModel != "text-embedding-3-small" || c.EmbeddingsDimensions != 1536 || c.SummaryMaxOutputTokens != 6000 || c.TranscribeModel != "gpt-transcribe" {
		t.Errorf("defaults = %+v", c)
	}

	c.BaseURL = "http://api.example.com/v1"
	c.SummaryMaxOutputTokens = 10
	c.SummaryTimeout = 0
	if errs := c.Validate(); len(errs) != 3 {
		t.Errorf("invalid: %v", errs)
	}

	c.Enabled = false
	if c.Validate() != nil {
		t.Error("disabled config is not checked")
	}
}

func TestMissingCredentials(t *testing.T) {
	c := Config{}
	c.Defaults()
	s := NewSummary(c, &Prompt{}, nil, "en", aggregate.Options{}, nil)
	if code(s.Check()) != models.CodeMissingCredentials {
		t.Errorf("no key: %v", s.Check())
	}
	c.APIKey = "k"
	s = NewSummary(c, &Prompt{}, nil, "en", aggregate.Options{}, nil)
	if err := s.Check(); code(err) != models.CodeMissingCredentials || !strings.Contains(err.Error(), "OPENAI_SUMMARY_MODEL") {
		t.Errorf("no model: %v", err)
	}
	if NewEmbeddings(c, aggregate.Options{}, nil).Check() != nil {
		t.Error("embeddings have a default model")
	}
	c.TranscribeModel = ""
	if code(NewTranscribe(c, nil).Check()) != models.CodeMissingCredentials {
		t.Error("transcribe without model")
	}
}

func TestClassifyQuota(t *testing.T) {
	e := classify(429, []byte(`{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}`))
	if e.Code != models.CodeInsufficientCredits || e.Retryable || !strings.Contains(e.Message, "quota") {
		t.Errorf("quota = %+v", e)
	}
	e = classify(429, []byte(`{"error":{"message":"Rate limit","code":"rate_limit_exceeded"}}`))
	if e.Code != models.CodeRateLimited || !e.Retryable {
		t.Errorf("rate limit = %+v", e)
	}
}

// --- embeddings

func summaryResult() *models.ProviderResult {
	r := &models.ProviderResult{Provider: providers.OpenAISummary, Status: models.StatusComplete}
	r.Ensure().Summary = &models.Summary{
		Description: models.Descriptions{Long: "a long description", Production: "clean", Vibe: "calm"},
		Moods:       []string{"calm"},
		SearchText:  "calm sine",
	}
	return r
}

func embedRequest() *providers.Request {
	res := providers.NewResults()
	res.Put(summaryResult())
	return &providers.Request{Job: &models.Job{JobID: "j"}, Options: models.DefaultOptions(), Results: res, SHA256: "sha"}
}

func embedServer(t *testing.T, vectors func(i int) []any) *server {
	return mock(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		var req struct {
			Input      []string `json:"input"`
			Dimensions int      `json:"dimensions"`
		}
		json.Unmarshal(body, &req)
		var data []string
		for i := range req.Input {
			v, _ := json.Marshal(vectors(i))
			data = append(data, `{"index":`+string(rune('0'+i))+`,"embedding":`+string(v)+`}`)
		}
		io.WriteString(w, `{"model":"text-embedding-3-small","data":[`+strings.Join(data, ",")+`],"usage":{"prompt_tokens":12}}`)
	})
}

func TestEmbeddingsOK(t *testing.T) {
	s := embedServer(t, func(i int) []any { return []any{1, 0, 0, float64(i)} })
	e := NewEmbeddings(config(s.srv.URL), aggregate.Options{}, nil)

	r, err := e.Analyze(context.Background(), embedRequest())
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != models.StatusComplete || len(r.Out.Embeddings) != 3 || r.Usage.InputTokens != 12 {
		t.Fatalf("result = %+v", r)
	}
	types := []string{}
	for _, x := range r.Out.Embeddings {
		types = append(types, x.Type)
		if x.Dimensions != 4 || x.SourceHash != "sha" || len(x.InputHash) != 64 || x.Model != "text-embedding-3-small" {
			t.Errorf("embedding = %+v", x)
		}
	}
	if strings.Join(types, ",") != "description,mood,search" {
		t.Errorf("types = %v", types)
	}
	if !strings.Contains(s.bodies[0], `"dimensions":4`) || !strings.Contains(s.bodies[0], `"encoding_format":"float"`) {
		t.Errorf("request = %s", s.bodies[0])
	}
}

func TestEmbeddingsDimensionMismatch(t *testing.T) {
	// every vector wrong: failed, invalid_embedding
	s := embedServer(t, func(i int) []any { return []any{1, 0} })
	r, err := NewEmbeddings(config(s.srv.URL), aggregate.Options{}, nil).Analyze(context.Background(), embedRequest())
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != models.StatusFailed || r.Error.Code != models.CodeInvalidEmbedding || len(r.Warnings) != 3 {
		t.Errorf("mismatch = %+v", r)
	}

	// one wrong: partial, never cut
	s = embedServer(t, func(i int) []any {
		if i == 1 {
			return []any{1, 0, 0, 0, 0}
		}
		return []any{1, 0, 0, 0}
	})
	r, _ = NewEmbeddings(config(s.srv.URL), aggregate.Options{}, nil).Analyze(context.Background(), embedRequest())
	if r.Status != models.StatusPartial || len(r.Out.Embeddings) != 2 {
		t.Errorf("one mismatch = %+v", r)
	}
	for _, x := range r.Out.Embeddings {
		if len(x.Vector) != 4 {
			t.Error("vector cut")
		}
	}
}

func TestEmbeddingsInvalidNumbers(t *testing.T) {
	for _, bad := range []string{`NaN`, `"NaN"`, `1e60`, `Infinity`} {
		s := mock(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
			io.WriteString(w, `{"model":"m","data":[{"index":0,"embedding":[1,`+bad+`,0,0]},{"index":1,"embedding":[1,0,0,0]},{"index":2,"embedding":[1,0,0,0]}]}`)
		})
		r, err := NewEmbeddings(config(s.srv.URL), aggregate.Options{}, nil).Analyze(context.Background(), embedRequest())
		if err == nil && r.Status.Useful() {
			for _, e := range r.Out.Embeddings {
				for _, v := range e.Vector {
					if v != v || v > 1e38 || v < -1e38 {
						t.Errorf("%s: a non finite value was accepted", bad)
					}
				}
			}
			continue
		}
		if err != nil && code(err) != models.CodeBadResponse {
			t.Errorf("%s: %v", bad, err)
		}
	}
}

func TestEmbeddingsCountMismatchAndNoInput(t *testing.T) {
	s := mock(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		io.WriteString(w, `{"model":"m","data":[{"index":0,"embedding":[1,0,0,0]}]}`)
	})
	_, err := NewEmbeddings(config(s.srv.URL), aggregate.Options{}, nil).Analyze(context.Background(), embedRequest())
	if code(err) != models.CodeBadResponse {
		t.Errorf("count mismatch: %v", err)
	}

	empty := &providers.Request{Job: &models.Job{}, Options: models.DefaultOptions(), Results: providers.NewResults()}
	r, err := NewEmbeddings(config(s.srv.URL), aggregate.Options{}, nil).Analyze(context.Background(), empty)
	if err != nil || r.Status != models.StatusSkipped || r.Error.Code != models.CodeNoInput {
		t.Errorf("no input: %+v %v", r, err)
	}
	if s.hits.Load() != 1 {
		t.Error("a request without input was sent")
	}
}

// --- transcription

func toneRequest(t *testing.T) *providers.Request {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg is not in PATH")
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "tone.flac")
	out, err := exec.Command("ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "flac", src).CombinedOutput()
	if err != nil {
		t.Fatalf("%v %s", err, out)
	}

	probe := &audio.Probe{Duration: 2, Channels: 1, SampleRate: 44100}
	return &providers.Request{
		Job: &models.Job{JobID: "j"}, Options: models.DefaultOptions(), Results: providers.NewResults(), Probe: probe, Original: src, Dir: dir,
		Prep: &audio.Preparer{Tools: &audio.Tools{FFmpeg: "ffmpeg"}, Original: src, Probe: probe, Dir: dir},
	}
}

func TestTranscribeJSON(t *testing.T) {
	req := toneRequest(t)
	s := mock(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		io.WriteString(w, `{"text":"  hello there  ","usage":{"type":"tokens","input_tokens":50,"output_tokens":5,"input_token_details":{"audio_tokens":40}}}`)
	})

	r, err := NewTranscribe(config(s.srv.URL), nil).Analyze(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	l := r.Out.Lyrics
	if l.Text != "hello there" || !l.Available || l.Source != "original" || l.Model != "gpt-transcribe" || len(l.Segments) != 0 {
		t.Errorf("lyrics = %+v", l)
	}
	if r.Usage.InputTokens != 50 || r.Usage.OutputTokens != 5 || r.Usage.AudioInputTokens != 40 {
		t.Errorf("usage = %+v", r.Usage)
	}
	if s.paths[0] != "/v1/audio/transcriptions" || !strings.HasPrefix(s.ctypes[0], "multipart/form-data") {
		t.Errorf("request %s %s", s.paths[0], s.ctypes[0])
	}
	if !strings.Contains(s.bodies[0], "gpt-transcribe") || !strings.Contains(s.bodies[0], `name="response_format"`+"\r\n\r\njson") || strings.Contains(s.bodies[0], "timestamp_granularities") {
		t.Error("json request fields")
	}
}

func TestTranscribeVerboseJSON(t *testing.T) {
	req := toneRequest(t)
	r := &models.ProviderResult{Provider: "demucs", Status: models.StatusComplete}
	stem := req.Original // a local file stands in for the vocals stem
	r.Ensure().Artifacts = map[string]string{"vocals": stem}
	req.Results.Put(r)

	s := mock(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		io.WriteString(w, `{"text":"la la","language":"english","duration":2.0,
		  "segments":[
		    {"start":0.0,"end":1.0,"text":" la ","avg_logprob":-0.2,"no_speech_prob":0.1},
		    {"start":1.0,"end":2.0,"text":"ghost","avg_logprob":-1.5,"no_speech_prob":0.9},
		    {"start":1.5,"end":2.0,"text":"   ","avg_logprob":-0.1,"no_speech_prob":0.0}
		  ],
		  "usage":{"type":"duration","seconds":2}}`)
	})

	cfg := config(s.srv.URL)
	cfg.TranscribeModel = "whisper-1"
	res, err := NewTranscribe(cfg, nil).Analyze(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	l := res.Out.Lyrics
	if l.Source != "vocals" || l.Language != "english" || len(l.Segments) != 1 || l.Segments[0].Text != "la" || l.Segments[0].End != 1 {
		t.Errorf("lyrics = %+v", l)
	}
	if res.Usage.AudioSeconds != 2 {
		t.Errorf("usage = %+v", res.Usage)
	}
	if !strings.Contains(s.bodies[0], "verbose_json") || !strings.Contains(s.bodies[0], "timestamp_granularities[]") {
		t.Error("verbose request fields")
	}
}

func TestTranscribeNoWordsAndUnsafe(t *testing.T) {
	req := toneRequest(t)
	s := mock(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		io.WriteString(w, `{"text":""}`)
	})
	r, err := NewTranscribe(config(s.srv.URL), nil).Analyze(context.Background(), req)
	if err != nil || r.Out.Lyrics.Available || len(r.Warnings) == 0 {
		t.Errorf("no words: %+v %v", r, err)
	}

	// a billable upload is not sent twice after an ambiguous 500
	fail := mock(t, func(w http.ResponseWriter, r *http.Request, body []byte) { w.WriteHeader(500) })
	cfg := config(fail.srv.URL)
	cfg.Attempts = 3
	_, err = NewTranscribe(cfg, nil).Analyze(context.Background(), req)
	if code(err) != models.CodeAmbiguousRequest || fail.hits.Load() != 1 {
		t.Errorf("500: %v after %d", err, fail.hits.Load())
	}
}

// --- summary

func newSummary(t *testing.T, url string) *Summary {
	t.Helper()
	prompt, err := LoadPrompt(filepath.Join(root, "prompts/music_reporter.md"))
	if err != nil {
		t.Fatal(err)
	}
	s, err := schema.Load(filepath.Join(root, "schemas/music_summary.json"))
	if err != nil {
		t.Fatal(err)
	}
	return NewSummary(config(url), prompt, s, "en", aggregate.Options{}, nil)
}

func validSummary() string {
	e := []string{}
	s := models.Summary{
		Title:       "Tone",
		Description: models.Descriptions{Short: "s", Medium: "m", Long: "l", Editorial: "e", Production: "p", Vibe: "v"},
		Genres:      models.SummaryGenres{Primary: "experimental", Secondary: e, Related: e},
		Moods:       []string{"Calm", "calm", " "}, Emotions: e, Themes: e, Instruments: e, Textures: e, Influences: e, Eras: e,
		Vocals:     models.Vocals{Styles: e, Languages: e},
		Production: models.Production{Style: e, Character: e, Arrangement: e, Effects: e},
		Activities: e, Situations: e, Seasons: e, TimeOfDay: e, AudienceHypotheses: e, PlaylistTags: e, SearchTags: e,
		Highlights: e, Strengths: e, Uncertainties: e, Contradictions: e, SearchText: "tone",
		SimilarArtists: []models.SummarySimilarArtist{}, SimilarTracks: []models.SummarySimilarTrack{},
	}
	data, _ := json.Marshal(s)
	// the model always answers these keys; the published type omits them when empty
	var out map[string]any
	json.Unmarshal(data, &out)
	for _, k := range []string{"similar_artists", "similar_tracks"} {
		if _, ok := out[k]; !ok {
			out[k] = []any{}
		}
	}
	if _, ok := out["lyrics"]; !ok {
		out["lyrics"] = nil
	}
	data, _ = json.Marshal(out)
	return string(data)
}

func answer(status string, content any, extra string) string {
	c, _ := json.Marshal(content)
	return `{"id":"resp_1","model":"test-model-2026","status":"` + status + `"` + extra + `,"output":[{"type":"reasoning"},{"type":"message","content":[` + string(c) + `]}],"usage":{"input_tokens":1000,"output_tokens":200,"input_tokens_details":{"cached_tokens":100}}}`
}

func summaryRequest() *providers.Request {
	res := providers.NewResults()
	ff := &models.ProviderResult{Provider: "ffmpeg", Status: models.StatusComplete}
	ff.Ensure().Technical = &models.Technical{Format: "flac"}
	res.Put(ff)
	return &providers.Request{Job: &models.Job{JobID: "j", Artist: "A", URL: "https://s3.example.com/x?sig=presigned"}, Options: models.DefaultOptions(), Results: res}
}

func runSummary(t *testing.T, body string) (*models.ProviderResult, error, *server) {
	s := mock(t, func(w http.ResponseWriter, r *http.Request, b []byte) { io.WriteString(w, body) })
	r, err := newSummary(t, s.srv.URL).Analyze(context.Background(), summaryRequest())
	return r, err, s
}

func TestSummaryOK(t *testing.T) {
	r, err, s := runSummary(t, answer("completed", map[string]any{"type": "output_text", "text": validSummary()}, ""))
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != models.StatusComplete || r.Model != "test-model-2026" || r.Usage.CachedTokens != 100 || r.Data["response_id"] != "resp_1" {
		t.Errorf("result = %+v", r)
	}
	if r.Data["prompt_sha256"] == "" || r.Data["prompt_version"] == "" {
		t.Error("prompt provenance")
	}
	sum := r.Out.Summary
	if len(sum.Moods) != 1 || sum.Moods[0] != "Calm" || sum.Language != "en" {
		t.Errorf("Clean / language: %+v", sum.Moods)
	}

	var req map[string]any
	json.Unmarshal([]byte(s.bodies[0]), &req)
	format := req["text"].(map[string]any)["format"].(map[string]any)
	if format["type"] != "json_schema" || format["strict"] != true || req["store"] != false || req["model"] != "test-model" {
		t.Errorf("request = %v", req)
	}
	if strings.Contains(s.bodies[0], "presigned") || strings.Contains(s.bodies[0], "s3.example.com") {
		t.Error("the presigned url went to the model")
	}
}

// refSummary is the summary with the genre reference of prompts/.
func refSummary(t *testing.T, url string) *Summary {
	t.Helper()
	ref, err := genres.Load(filepath.Join(root, "prompts/refgenres.txt"))
	if err != nil {
		t.Fatal(err)
	}

	a := newSummary(t, url)
	a.Vocabulary = map[string][]string{"genres": {"synthpop"}, "moods": {"calm"}}

	_, _, before := a.PromptInfo()
	err = a.UseGenres(ref)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, after := a.PromptInfo(); after == before || len(after) != 64 {
		t.Error("the schema hash does not tell the reference")
	}

	return a
}

// withGenres is validSummary with other genres.
func withGenres(primary string, secondary, related []string) string {
	var s map[string]any
	json.Unmarshal([]byte(validSummary()), &s)
	s["genres"] = map[string]any{"primary": primary, "secondary": secondary, "related": related}
	data, _ := json.Marshal(s)
	return string(data)
}

func TestSummaryGenreReference(t *testing.T) {
	text := withGenres("pop", []string{"pop.synth", "pop", "pop.synth"}, []string{"alternative.shoegaze", "pop.synth"})
	s := mock(t, func(w http.ResponseWriter, r *http.Request, b []byte) {
		io.WriteString(w, answer("completed", map[string]any{"type": "output_text", "text": text}, ""))
	})

	r, err := refSummary(t, s.srv.URL).Analyze(context.Background(), summaryRequest())
	if err != nil || r.Status != models.StatusComplete {
		t.Fatalf("result = %+v %v", r, err)
	}

	// the keys of the reference with their numbers, none repeated
	g := r.Out.Summary.Genres
	ids, _ := json.Marshal(g.IDs)
	if g.Primary != "pop" || len(g.Secondary) != 1 || g.Secondary[0] != "pop.synth" || len(g.Related) != 1 || g.Related[0] != "alternative.shoegaze" {
		t.Errorf("genres = %+v", g)
	}
	if g.IDs == nil || g.IDs.Primary != 1 || len(g.IDs.Secondary) != 1 || g.IDs.Secondary[0] != 2 || len(g.IDs.Related) != 1 || g.IDs.Related[0] < 1 {
		t.Errorf("ids = %s", ids)
	}
	if len(r.Data["genres_sha256"].(string)) != 64 {
		t.Error("the reference is not in the provenance")
	}

	// the request: the keys as an enum, the list in the instructions,
	// no free genre labels
	var req struct {
		Instructions string `json:"instructions"`
		Input        []struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"input"`
		Text struct {
			Format struct {
				Schema struct {
					Defs struct {
						Genre struct {
							Enum []string `json:"enum"`
						} `json:"genre"`
						Root struct {
							Enum []string `json:"enum"`
						} `json:"genre_root"`
					} `json:"$defs"`
					Properties struct {
						Genres struct {
							Properties map[string]map[string]any `json:"properties"`
						} `json:"genres"`
					} `json:"properties"`
				} `json:"schema"`
			} `json:"format"`
		} `json:"text"`
	}
	json.Unmarshal([]byte(s.bodies[0]), &req)

	enum := req.Text.Format.Schema.Defs.Genre.Enum
	if len(enum) < 500 || enum[0] != "pop" || enum[1] != "pop.synth" {
		t.Errorf("enum = %d", len(enum))
	}

	// the primary genre is a genre family: the #root keys only
	roots := req.Text.Format.Schema.Defs.Root.Enum
	if len(roots) < 10 || len(roots) >= len(enum) || roots[0] != "pop" || strings.Contains(strings.Join(roots, " "), ".") || strings.Contains(" "+strings.Join(roots, " ")+" ", " other ") {
		t.Errorf("roots = %v", roots)
	}

	p := req.Text.Format.Schema.Properties.Genres.Properties
	if len(p["primary"]) != 1 || p["primary"]["$ref"] != "#/$defs/genre_root" || p["secondary"]["items"].(map[string]any)["$ref"] != "#/$defs/genre" || p["related"]["items"].(map[string]any)["$ref"] != "#/$defs/genre" {
		t.Errorf("genres schema = %v", p)
	}

	if !strings.Contains(req.Instructions, "only values of genres.primary: pop, rock, ") {
		t.Error("the root genres are not in the instructions")
	}
	if !strings.Contains(req.Instructions, "Genre reference") || !strings.Contains(req.Instructions, "\npop.synth = Synth Pop\n") || !strings.HasSuffix(req.Instructions, "other = Other") {
		t.Error("the reference is not in the instructions")
	}

	var payload struct {
		Vocabulary map[string][]string `json:"normalization_vocabulary"`
	}
	json.Unmarshal([]byte(req.Input[0].Content[0].Text), &payload)
	if payload.Vocabulary["genres"] != nil || len(payload.Vocabulary["moods"]) != 1 {
		t.Errorf("vocabulary = %v", payload.Vocabulary)
	}
}

func TestSummaryGenreNotInReference(t *testing.T) {
	for _, text := range []string{
		withGenres("synthpop", []string{}, []string{}),
		withGenres("pop", []string{"Synth Pop"}, []string{}),
		withGenres("pop", []string{}, []string{"dream_pop"}),
		withGenres("", []string{}, []string{}),
		// a subgenre is never the primary genre
		withGenres("pop.synth", []string{}, []string{}),
		withGenres("rnb.contemporary", []string{"pop.soul"}, []string{}),
		withGenres("other", []string{}, []string{}),
	} {
		s := mock(t, func(w http.ResponseWriter, r *http.Request, b []byte) {
			io.WriteString(w, answer("completed", map[string]any{"type": "output_text", "text": text}, ""))
		})

		r, err := refSummary(t, s.srv.URL).Analyze(context.Background(), summaryRequest())
		if err != nil || r.Status != models.StatusFailed || r.Error.Code != models.CodeSchemaViolation || r.Out != nil && r.Out.Summary != nil {
			t.Errorf("a genre outside the reference went through: %+v %v", r, err)
		}
	}
}

func TestSummaryWithoutReference(t *testing.T) {
	r, err, s := runSummary(t, answer("completed", map[string]any{"type": "output_text", "text": withGenres("synthpop", []string{"dream_pop"}, []string{})}, ""))
	if err != nil || r.Status != models.StatusComplete {
		t.Fatalf("result = %+v %v", r, err)
	}
	if g := r.Out.Summary.Genres; g.Primary != "synthpop" || g.IDs != nil || r.Data["genres_sha256"] != nil {
		t.Errorf("genres = %+v", g)
	}
	if strings.Contains(s.bodies[0], "$defs") || strings.Contains(s.bodies[0], "pop.synth = Synth Pop") {
		t.Error("a reference went to the model")
	}
}

func TestSummaryFailures(t *testing.T) {
	cases := []struct {
		name, body, code string
	}{
		{"refusal", answer("completed", map[string]any{"type": "refusal", "refusal": "I cannot help"}, ""), models.CodeRefusal},
		{"incomplete", answer("incomplete", map[string]any{"type": "output_text", "text": `{"title":`}, `,"incomplete_details":{"reason":"max_output_tokens"}`), models.CodeIncomplete},
		{"schema violation extra", answer("completed", map[string]any{"type": "output_text", "text": strings.Replace(validSummary(), `{"`, `{"score":0.9,"`, 1)}, ""), models.CodeSchemaViolation},
		{"schema violation missing", answer("completed", map[string]any{"type": "output_text", "text": `{"title":"x"}`}, ""), models.CodeSchemaViolation},
		{"not json", answer("completed", map[string]any{"type": "output_text", "text": `here is your summary`}, ""), models.CodeSchemaViolation},
		{"empty", answer("completed", map[string]any{"type": "output_text", "text": ""}, ""), models.CodeBadResponse},
		{"failed status", answer("failed", map[string]any{"type": "output_text", "text": validSummary()}, ""), models.CodeProviderError},
		{"error object", answer("completed", map[string]any{"type": "output_text", "text": validSummary()}, `,"error":{"code":"server_error","message":"boom"}`), models.CodeProviderError},
	}

	for _, c := range cases {
		r, err, _ := runSummary(t, c.body)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if r.Status != models.StatusFailed || r.Error == nil || r.Error.Code != c.code {
			t.Errorf("%s: %+v %+v", c.name, r.Status, r.Error)
		}
		if r.Out != nil && r.Out.Summary != nil {
			t.Errorf("%s: a failed answer carries a summary", c.name)
		}
		if r.Usage == nil || r.Usage.InputTokens != 1000 {
			t.Errorf("%s: usage of a failed call is kept for the cost", c.name)
		}
	}

	if r, err, _ := runSummary(t, `not json`); err == nil || code(err) != models.CodeBadResponse {
		t.Errorf("body not json: %+v %v", r, err)
	}
}

func TestSummaryUnsafeNoRetry(t *testing.T) {
	var n atomic.Int32
	s := mock(t, func(w http.ResponseWriter, r *http.Request, b []byte) {
		n.Add(1)
		w.WriteHeader(500)
	})
	sum := newSummary(t, s.srv.URL)
	sum.client.Attempts = 3
	_, err := sum.Analyze(context.Background(), summaryRequest())
	if code(err) != models.CodeAmbiguousRequest || n.Load() != 1 {
		t.Errorf("500: %v after %d", err, n.Load())
	}
}

func TestSummaryEstimate(t *testing.T) {
	s := newSummary(t, "https://api.example.com")
	model, u := s.Estimate(summaryRequest())
	if model != "test-model" || u.OutputTokens != 6000 || u.InputTokens <= 16000 || u.Requests != 1 {
		t.Errorf("estimate = %s %+v", model, u)
	}
	p, version, sha := s.PromptInfo()
	if p == nil || version == "" || len(sha) != 64 {
		t.Error("PromptInfo")
	}
}

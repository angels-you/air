package clap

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
)

// TestAnalyze checks the multipart request and the decoded answer.
func TestAnalyze(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/analyze" || r.Header.Get("Authorization") != "Bearer test" || r.ContentLength <= 0 {
			t.Error("bad request", r.URL, r.Header, r.ContentLength)
		}

		f, h, err := r.FormFile("audio")
		if err != nil {
			t.Error(err)
			return
		}

		body, _ := io.ReadAll(f)
		if string(body) != "audio" || h.Filename != "song.wav" {
			t.Error("bad file", string(body), h.Filename)
		}

		var o Options
		err = json.Unmarshal([]byte(r.FormValue("options")), &o)
		if err != nil || o.SegmentSeconds != 10 || o.SegmentOverlap == nil || *o.SegmentOverlap != 0 || !o.IncludeSegments || o.Dictionaries["genres"][0].Prompt != "pop music" {
			t.Error("bad options", r.FormValue("options"), err)
		}

		json.NewEncoder(w).Encode(map[string]any{
			"model": "m", "revision": "r", "dimensions": 2, "duration_seconds": 12.5, "segments_used": 1,
			"normalized": true, "aggregation": "mean_pooling", "embedding": []float32{1, 0},
			"cohesion":   map[string]any{"mean": 1, "min": 1},
			"segments":   []map[string]any{{"start": 0, "end": 10, "embedding": []float32{1, 0}}},
			"score_type": ScoreCosine,
			"tags":       map[string]any{"genres": []map[string]any{{"label": "pop", "score": 0.4, "support": 1}}},
		})
	}))
	defer srv.Close()

	c, err := New(srv.URL, "test", nil)
	if err != nil {
		t.Fatal(err)
	}

	zero := 0.0
	o := Options{SegmentSeconds: 10, SegmentOverlap: &zero, IncludeSegments: true, Dictionaries: map[string][]Label{"genres": {{Label: "pop", Prompt: "pop music"}}}}

	// the reader is longer than size: only size bytes are the file
	v, err := c.Analyze(context.Background(), strings.NewReader("audio-and-more"), 5, "/tmp/x/song.wav", o)
	if err != nil {
		t.Fatal(err)
	}

	if v.Model != "m" || v.Dimensions != 2 || v.SegmentsUsed != 1 || v.Tags["genres"][0].Label != "pop" || v.Tags["genres"][0].Support != 1 || len(v.Segments[0].Embedding) != 2 || v.Cohesion.Min != 1 {
		t.Fatalf("%+v", v)
	}
}

// TestAnalyzeInvalidVector rejects an answer with a wrong vector.
func TestAnalyzeInvalidVector(t *testing.T) {
	answer := `{"dimensions":3,"embedding":[1,0]}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Write([]byte(answer))
	}))
	defer srv.Close()

	c, _ := New(srv.URL, "", nil)
	_, err := c.Analyze(context.Background(), strings.NewReader("a"), 1, "a.wav", Options{})
	if err == nil {
		t.Fatal("a short vector was accepted")
	}

	_, err = c.Analyze(context.Background(), nil, 0, "a.wav", Options{})
	if err == nil {
		t.Fatal("no audio was accepted")
	}
}

// TestEmbedText checks the text request.
func TestEmbedText(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Texts []string `json:"texts"`
		}
		err := json.NewDecoder(r.Body).Decode(&in)
		if r.URL.Path != "/v1/embed/text" || err != nil || len(in.Texts) != 1 || in.Texts[0] != "pop" {
			t.Error(r.URL, in, err)
		}

		json.NewEncoder(w).Encode(map[string]any{"dimensions": 2, "texts": in.Texts, "embeddings": [][]float32{{0, 1}}})
	}))
	defer srv.Close()

	c, _ := New(srv.URL, "", nil)
	v, err := c.EmbedText(context.Background(), []string{"pop"})
	if err != nil || len(v.Embeddings) != 1 {
		t.Fatal(v, err)
	}

	_, err = c.EmbedText(context.Background(), nil)
	if err == nil {
		t.Fatal("no texts were accepted")
	}
}

// TestError decodes the error answer of the service.
func TestError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.WriteHeader(502)
			w.Write([]byte("bad gateway"))
			return
		}

		w.Header().Set("Retry-After", "10")
		w.WriteHeader(429)
		w.Write([]byte(`{"error":{"code":"busy","message":"CLAP is busy, retry later"}}`))
	}))
	defer srv.Close()

	c, _ := New(srv.URL, "", nil)

	var e *Error
	_, err := c.Info(context.Background())
	if !errors.As(err, &e) || e.Status != 429 || e.Code != "busy" || e.RetryAfter != "10" || !strings.Contains(e.Message, "busy") {
		t.Fatal(err)
	}

	err = c.Health(context.Background())
	if !errors.As(err, &e) || e.Status != 502 || e.Code != "" || e.Message != "bad gateway" {
		t.Fatal(err)
	}
}

// TestNew rejects urls that are not a plain http base.
func TestNew(t *testing.T) {
	for _, u := range []string{"", "clap:8080", "ftp://clap", "http://u:p@clap", "http://clap?x=1"} {
		_, err := New(u, "", nil)
		if err == nil {
			t.Error("accepted", u)
		}
	}
}

// TestValidAndCosine checks the vector helpers.
func TestValidAndCosine(t *testing.T) {
	if Valid([]float32{1, 0}, 2) != nil || Valid([]float32{1}, 2) == nil || Valid(nil, 0) == nil || Valid([]float32{float32(math.NaN()), 0}, 2) == nil || Valid([]float32{float32(math.Inf(1)), 0}, 2) == nil {
		t.Fatal("Valid")
	}

	v, err := Cosine([]float32{1, 0}, []float32{-1, 0})
	if err != nil || v != -1 {
		t.Fatal(v, err)
	}

	_, err = Cosine([]float32{0}, []float32{1})
	if err == nil {
		t.Fatal("zero vector accepted")
	}
}

// TestLoadDictionaries reads the prompts format and names what is missing.
func TestLoadDictionaries(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "genres.json"), []byte(`{"version":"1","labels":[{"label":"pop","prompt":"pop music"},{"label":"pop","prompt":"again"},{"label":"","prompt":"x"},{"label":"rock","prompt":" rock music "}]}`), 0o600)
	os.WriteFile(filepath.Join(dir, "moods.json"), []byte(`{broken`), 0o600)
	os.WriteFile(filepath.Join(dir, "eras.json"), []byte(`{"labels":[]}`), 0o600)

	d, missing := LoadDictionaries(dir, "genres", "moods", "eras", "vocals")
	if len(d) != 1 || len(d["genres"]) != 2 || d["genres"][1] != (Label{Label: "rock", Prompt: "rock music"}) {
		t.Fatalf("%+v", d)
	}

	if strings.Join(missing, ",") != "moods,eras,vocals" {
		t.Fatal(missing)
	}
}

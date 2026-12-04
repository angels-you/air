package client

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestAnalyze checks the multipart request and the decoded answer.
func TestAnalyze(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/analyze" || r.Method != http.MethodPost || r.Header.Get("Authorization") != "Bearer secret" {
			t.Error("bad request", r.Method, r.URL.Path)
		}

		err := r.ParseMultipartForm(1 << 20)
		if err != nil {
			t.Error(err)
			return
		}

		if r.FormValue("segments") != "true" || r.FormValue("top_k") != "3" {
			t.Error("bad fields", r.Form)
		}

		var sets map[string][]Label
		err = json.Unmarshal([]byte(r.FormValue("labels")), &sets)
		if err != nil || len(sets["genres"]) != 1 || sets["genres"][0].Prompt != "pop music" {
			t.Error("bad labels", r.FormValue("labels"))
		}

		f, _, err := r.FormFile("file")
		if err != nil {
			t.Error(err)
			return
		}
		defer f.Close()

		b, _ := io.ReadAll(f)
		if string(b) != "audio" {
			t.Error("bad file")
		}

		io.WriteString(w, `{"version":"0.1.0","duration":12.5,
			"muq":{"model":"OpenMuQ/MuQ-large-msd-iter","revision":"r1","layer":12,"layers":13,"dimensions":2,"normalized":true,"pooling":"mean_pooling","windows":1,"vector":[0.6,0.8]},
			"mulan":{"model":"OpenMuQ/MuQ-MuLan-large","revision":"r2","dimensions":2,"normalized":true,"windows":2,"cohesion":{"mean":0.9,"min":0.8},"vector":[0.8,0.6],
				"segments":[{"start":0,"end":10,"vector":[1,0]}]},
			"tags":{"score_type":"cosine_similarity","labels_hash":"h","top_k":3,"sets":{"genres":[{"label":"pop","score":0.31,"support":1}]}},
			"elapsed_ms":42,"warnings":[]}`)
	}))
	defer s.Close()

	top := 3
	o := Options{Labels: map[string][]Label{"genres": {{Label: "pop", Prompt: "pop music"}}}, Segments: true, TopK: &top}
	r, err := New(s.URL+"/", "secret").Analyze(context.Background(), "a.wav", strings.NewReader("audio"), o)
	if err != nil {
		t.Fatal(err)
	}

	if r.MuQ == nil || *r.MuQ.Layer != 12 || r.MuQ.Dimensions != 2 || len(r.MuQ.Vector) != 2 {
		t.Fatalf("muq %+v", r.MuQ)
	}

	if r.MuLan == nil || r.MuLan.Layer != nil || r.MuLan.Cohesion.Min != 0.8 || len(r.MuLan.Segments) != 1 || r.MuLan.Segments[0].End != 10 {
		t.Fatalf("mulan %+v", r.MuLan)
	}

	if r.Tags.ScoreType != "cosine_similarity" || r.Tags.Sets["genres"][0].Label != "pop" || r.Tags.Sets["genres"][0].Support != 1 || r.ElapsedMS != 42 {
		t.Fatalf("tags %+v", r.Tags)
	}
}

// TestErrors checks the error answers and a transport error.
func TestErrors(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/readyz":
			w.WriteHeader(503)
			io.WriteString(w, `{"code":"not_ready","message":"models are loading"}`)
		case "/v1/text":
			http.Error(w, "plain text", 500)
		default:
			io.WriteString(w, "not json")
		}
	}))

	c := New(s.URL, "")
	var e *Error

	_, err := c.Ready(context.Background())
	if !errors.As(err, &e) || e.Status != 503 || e.Code != "not_ready" || e.Message != "models are loading" {
		t.Fatalf("%v", err)
	}

	_, err = c.Text(context.Background(), []string{"pop"})
	if !errors.As(err, &e) || e.Status != 500 || e.Code != "" || e.Message != "plain text" {
		t.Fatalf("%v", err)
	}

	_, err = c.Analyze(context.Background(), "a.wav", strings.NewReader("x"), Options{})
	if !errors.As(err, &e) || e.Code != "bad_answer" {
		t.Fatalf("%v", err)
	}

	_, err = c.AnalyzeFile(context.Background(), filepath.Join(t.TempDir(), "none.wav"), Options{})
	if !errors.As(err, &e) || e.Status != 0 {
		t.Fatalf("%v", err)
	}

	s.Close()
	_, err = c.Ready(context.Background())
	if !errors.As(err, &e) || e.Status != 0 {
		t.Fatalf("%v", err)
	}
}

// TestLoadLabels reads the dictionaries of a prompts folder.
func TestLoadLabels(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "genres.json"), []byte(`{"version":"1","labels":[{"label":"pop","prompt":"pop music"},{"label":"pop","prompt":"again"},{"label":" "},{"label":"rock"}]}`), 0o600)
	os.WriteFile(filepath.Join(dir, "moods.json"), []byte(`not json`), 0o600)
	os.WriteFile(filepath.Join(dir, "eras.json"), []byte(`{"labels":[]}`), 0o600)

	sets, missing := LoadLabels(dir, "genres", "moods", "eras", "vocals")
	if len(sets) != 1 || len(sets["genres"]) != 2 || sets["genres"][0].Prompt != "pop music" || sets["genres"][1].Label != "rock" {
		t.Fatalf("%+v", sets)
	}

	if strings.Join(missing, ",") != "moods,eras,vocals" {
		t.Fatal(missing)
	}
}

// TestLoadLabelsRepo reads the real dictionaries of the repository.
func TestLoadLabelsRepo(t *testing.T) {
	sets, missing := LoadLabels(filepath.Join("..", "..", "..", "prompts"), Dictionaries...)
	if len(missing) > 0 || len(sets) != len(Dictionaries) {
		t.Fatal(missing, len(sets))
	}

	for name, list := range sets {
		for _, l := range list {
			if l.Label == "" || l.Prompt == "" {
				t.Fatal(name, l)
			}
		}
	}
}

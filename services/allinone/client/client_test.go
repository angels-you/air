package client

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/angels-you/air/services/structure"
)

// TestAnalyze sends raw bytes with the key and reads the answer.
func TestAnalyze(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if r.Method != "POST" || r.URL.Path != "/v1/analyze" || r.Header.Get("Authorization") != "Bearer secret" ||
			r.Header.Get("Content-Type") != "application/octet-stream" || string(b) != "audio" {
			t.Errorf("bad request: %v", r)
		}

		io.WriteString(w, `{"model":"harmonix-all","version":"3.1.0","bpm":120,"beats":[0.5,1.0],"downbeats":[0.5],
			"beat_positions":[1,2],"beat_strength":0.9,"downbeat_strength":null,
			"segments":[{"start":0,"end":10,"label":"intro","confidence":0.8}]}`)
	}))
	defer s.Close()

	c := New(s.URL)
	c.APIKey = "secret"

	res, err := c.Analyze(context.Background(), strings.NewReader("audio"))
	if err != nil {
		t.Fatal(err)
	}

	if res.BPM == nil || *res.BPM != 120 || len(res.Beats) != 2 || len(res.BeatPositions) != 2 || res.Version != "3.1.0" {
		t.Fatalf("%+v", res)
	}
	if res.BeatStrength == nil || res.DownbeatStrength != nil {
		t.Fatalf("strengths: %v %v", res.BeatStrength, res.DownbeatStrength)
	}
	if len(res.Segments) != 1 || res.Segments[0].Confidence == nil || res.Segments[0].Boundary != nil {
		t.Fatalf("%+v", res.Segments)
	}
}

// TestErrors reads the error body of the service.
func TestErrors(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "30")
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"code":"busy","message":"another track is being analyzed"}}`)
	}))
	defer s.Close()

	_, err := New(s.URL).Analyze(context.Background(), strings.NewReader("audio"))

	var e *Error
	if !errors.As(err, &e) || e.Status != 429 || e.Code != "busy" || e.RetryAfter != "30" {
		t.Fatalf("%v", err)
	}

	// a body that is not ours
	s2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "bad gateway", 502)
	}))
	defer s2.Close()

	_, err = New(s2.URL).Analyze(context.Background(), strings.NewReader("audio"))
	if !errors.As(err, &e) || e.Status != 502 || e.Code != "" || e.Message != "bad gateway" {
		t.Fatalf("%v", err)
	}

	if _, err = New(s.URL).Analyze(context.Background(), nil); err == nil {
		t.Fatal("nil audio accepted")
	}
}

// TestReady tells a loaded model from a loading and a failed one.
func TestReady(t *testing.T) {
	status, body := 200, `{"status":"ready","model":"harmonix-all","model_loaded":true}`
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/readyz" && r.URL.Path != "/healthz" {
			t.Error(r.URL.Path)
		}

		w.WriteHeader(status)
		io.WriteString(w, body)
	}))
	defer s.Close()

	c := New(s.URL)

	h, err := c.Ready(context.Background())
	if err != nil || !h.ModelLoaded || h.Status != "ready" {
		t.Fatalf("%+v %v", h, err)
	}

	if h, err = c.Health(context.Background()); err != nil || h.Model != "harmonix-all" {
		t.Fatalf("%+v %v", h, err)
	}

	var e *Error

	status, body = 503, `{"status":"loading","model_loaded":false,"loading":true}`
	if _, err = c.Ready(context.Background()); !errors.As(err, &e) || e.Status != 503 || e.Code != "not_ready" {
		t.Fatalf("%v", err)
	}

	status, body = 503, `{"status":"failed","model_loaded":false,"error":"ValueError: checkpoint SHA-256 mismatch"}`
	if _, err = c.Ready(context.Background()); !errors.As(err, &e) || e.Code != "model_unavailable" || !strings.Contains(e.Message, "SHA-256") {
		t.Fatalf("%v", err)
	}
}

// TestAnalyzeStems streams the four stems as multipart fields.
func TestAnalyzeStems(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/analyze-stems" {
			t.Error(r.URL.Path)
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Error(err)
			return
		}

		for _, name := range []string{"bass", "drums", "other", "vocals"} {
			f, _, err := r.FormFile(name)
			if err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}

			b, _ := io.ReadAll(f)
			if string(b) != name+" audio" {
				t.Errorf("%s: %q", name, b)
			}
		}

		io.WriteString(w, `{"separator":"uploaded_stems","bpm":98}`)
	}))
	defer s.Close()

	dir := t.TempDir()
	path := func(name string) string {
		p := filepath.Join(dir, name+".wav")
		if err := os.WriteFile(p, []byte(name+" audio"), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}

	stems := Stems{Bass: path("bass"), Drums: path("drums"), Other: path("other"), Vocals: path("vocals")}

	res, err := New(s.URL).AnalyzeStems(context.Background(), stems)
	if err != nil || res.Separator != "uploaded_stems" || *res.BPM != 98 {
		t.Fatalf("%+v %v", res, err)
	}

	stems.Other = filepath.Join(dir, "missing.wav")
	if _, err = New(s.URL).AnalyzeStems(context.Background(), stems); err == nil {
		t.Fatal("missing stem accepted")
	}
}

// TestStructure answers the common structure interface over /v1/analyze.
func TestStructure(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if b, _ := io.ReadAll(r.Body); r.URL.Path != "/v1/analyze" || string(b) != "audio" {
			t.Errorf("bad request: %s %q", r.URL.Path, b)
		}

		io.WriteString(w, `{"model":"harmonix-all","version":"3.1.0","device":"cpu","duration":63,"processing_ms":1200,"bpm":120,
			"beats":[0.5,1.0],"downbeats":[0.5],"beat_positions":[1,2],
			"segments":[{"start":0,"end":2.5,"label":"start","confidence":0.7},
			{"start":2.5,"end":30,"label":"Verse","confidence":0.9},
			{"start":30,"end":60,"label":"chorus"},
			{"start":60,"end":63,"label":"end"}]}`)
	}))
	defer s.Close()

	path := filepath.Join(t.TempDir(), "a.wav")
	if err := os.WriteFile(path, []byte("audio"), 0o600); err != nil {
		t.Fatal(err)
	}

	// Client is a structure.Recognizer
	var rec structure.Recognizer = New(s.URL)

	res, err := rec.Structure(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}

	if res.Provider != "allinone" || res.Duration != 63 || res.Model != "harmonix-all" || res.Version != "3.1.0" || res.Device != "cpu" || res.ProcessingMS != 1200 {
		t.Fatalf("%+v", res)
	}

	// the silence around the music has the label of the interface
	var labels []string
	for _, seg := range res.Segments {
		labels = append(labels, seg.Label)
	}
	if strings.Join(labels, " ") != "silence verse chorus silence" {
		t.Fatalf("%v", labels)
	}
	if c := res.Segments[1].Confidence; c == nil || *c != 0.9 || res.Segments[2].Confidence != nil {
		t.Fatalf("%+v", res.Segments)
	}
}

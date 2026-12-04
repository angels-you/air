package musicnn

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestAnalyze checks the request and the decoding of the answer.
func TestAnalyze(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/analyze" {
			t.Errorf("request: %s %s", r.Method, r.URL)
		}

		q := r.URL.Query()
		if q.Get("models") != "MSD_musicnn,MTT_musicnn" || q.Get("embeddings") != "true" || q.Get("taggram") != "false" {
			t.Errorf("query: %s", r.URL.RawQuery)
		}

		if r.Header.Get("Authorization") != "Bearer secret" || r.ContentLength != 5 {
			t.Error("auth or length")
		}

		b, _ := io.ReadAll(r.Body)
		if string(b) != "audio" {
			t.Error("body")
		}

		io.WriteString(w, `{"library":"musicnn","version":"0.1.0","duration_seconds":7,"analyzed_seconds":5.984,"windows":2,"window_seconds":2.992,
			"models":[{"model":"MSD_musicnn","dataset":"Million Song Dataset","score_type":"sigmoid_tag_activation",
			"tags":[{"tag":"rock","mean":0.7,"max":0.9,"min":0.5,"std":0.2},{"tag":"pop","mean":null}],
			"embedding":[0.6,0.8],"embedding_dim":2,"embedding_normalized":true,"embedding_norm":3.5}]}`)
	}))
	defer srv.Close()

	c := New(srv.URL + "/")
	c.Token = "secret"

	got, err := c.Analyze(context.Background(), strings.NewReader("audio"), 5, Options{Models: []string{ModelMSD, ModelMTT}})
	if err != nil {
		t.Fatal(err)
	}

	m := got.Models[0]
	if got.Windows != 2 || got.AnalyzedSeconds != 5.984 || m.Model != ModelMSD || len(m.Tags) != 2 {
		t.Fatalf("result: %+v", got)
	}

	if m.Tags[0].Mean == nil || *m.Tags[0].Mean != 0.7 || *m.Tags[0].Max != 0.9 || m.Tags[1].Mean != nil {
		t.Errorf("tags: %+v", m.Tags)
	}

	if Valid(m.Embedding, m.EmbeddingDim) != nil || !Unit(m.Embedding) || *m.EmbeddingNorm != 3.5 {
		t.Errorf("embedding: %+v", m)
	}
}

// TestAnalyzeErrors checks the error answers and broken answers.
func TestAnalyzeErrors(t *testing.T) {
	status, body := 429, `{"error":"busy, retry later","code":"busy"}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(status)
		io.WriteString(w, body)
	}))
	defer srv.Close()

	c := New(srv.URL)

	_, err := c.Analyze(context.Background(), strings.NewReader("x"), 1, Options{})
	var e *Error
	if !errors.As(err, &e) || !e.Retryable() || e.Code != "busy" || e.Status != 429 {
		t.Fatalf("busy: %v", err)
	}

	status, body = 422, `{"error":"audio shorter than 2.98 seconds","code":"too_short"}`
	_, err = c.Analyze(context.Background(), strings.NewReader("x"), 1, Options{})
	if !errors.As(err, &e) || e.Retryable() || e.Code != "too_short" {
		t.Fatalf("too short: %v", err)
	}

	status, body = 502, `bad gateway`
	_, err = c.Analyze(context.Background(), strings.NewReader("x"), 1, Options{})
	if !errors.As(err, &e) || e.Message != "bad gateway" || !e.Retryable() {
		t.Fatalf("plain text: %v", err)
	}

	status, body = 200, `{"models":[]}`
	_, err = c.Analyze(context.Background(), strings.NewReader("x"), 1, Options{})
	if err == nil {
		t.Fatal("an empty answer passed")
	}

	status, body = 200, `not json`
	_, err = c.Analyze(context.Background(), strings.NewReader("x"), 1, Options{})
	if err == nil {
		t.Fatal("a broken answer passed")
	}

	_, err = c.Analyze(context.Background(), nil, 0, Options{})
	if err == nil {
		t.Fatal("no audio passed")
	}
}

// TestHealthAndModels checks the readiness route and the model list.
func TestHealthAndModels(t *testing.T) {
	health := `{"status":"ok","ready":true,"models":["MSD_musicnn"],"version":"0.1.0"}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			io.WriteString(w, health)
		case "/v1/models":
			io.WriteString(w, `{"models":[{"name":"MSD_musicnn","labels":["rock"],"embedding_dim":200}]}`)
		default:
			w.WriteHeader(404)
		}
	}))
	defer srv.Close()

	c := New(srv.URL)

	h, err := c.Health(context.Background())
	if err != nil || h.Version != "0.1.0" || h.Models[0] != ModelMSD {
		t.Fatalf("health: %+v %v", h, err)
	}

	m, err := c.Models(context.Background())
	if err != nil || len(m) != 1 || m[0].Labels[0] != "rock" || m[0].EmbeddingDim != 200 {
		t.Fatalf("models: %+v %v", m, err)
	}

	// up without models is not ready
	health = `{"status":"ok","ready":true,"models":[]}`
	_, err = c.Health(context.Background())
	var e *Error
	if !errors.As(err, &e) || e.Code != "not_ready" {
		t.Fatalf("not ready: %v", err)
	}

	srv.Close()
	_, err = c.Health(context.Background())
	if err == nil {
		t.Fatal("a closed service is healthy")
	}
}

// TestValid checks the embedding checks.
func TestValid(t *testing.T) {
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))

	if Valid([]float32{0.6, 0.8}, 2) != nil {
		t.Error("a good vector failed")
	}

	for name, v := range map[string][]float32{"short": {1}, "nan": {nan, 1}, "inf": {inf, 1}, "zeros": {0, 0}, "empty": nil} {
		if Valid(v, 2) == nil {
			t.Errorf("%s passed", name)
		}
	}

	if !Unit([]float32{0.6, 0.8}) || Unit([]float32{3, 4}) {
		t.Error("Unit")
	}
}

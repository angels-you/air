package panns

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestAnalyze(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.URL.Path != "/v1/analyze" || r.URL.Query().Get("top_k") != "5" || r.URL.Query().Get("segments") != "true" || r.Header.Get("Authorization") != "Bearer secret" || r.Header.Get("Content-Type") != "application/octet-stream" {
			t.Errorf("bad request: %v", r)
		}
		b, _ := io.ReadAll(r.Body)
		if string(b) != "audio" {
			t.Errorf("bad body: %q", b)
		}
		if r.URL.Query().Get("segment_top_k") != "5" || r.URL.Query().Get("embedding") != "true" {
			t.Errorf("bad query: %v", r.URL.RawQuery)
		}
		io.WriteString(w, `{"model":"Cnn14_mAP=0.431","version":"0123456789ab","embedding_dim":2048,"tags":[{"label":"Music","score":0.9,"max":0.95}],"classes":{"ids":["/m/04rlf"],"labels":["Music"],"mean":[0.9],"max":[0.95]},"timeline":{"starts":[0],"ends":[10],"scores":{"Music":[0.9]}}}`)
	}))
	defer s.Close()
	c := New(s.URL)
	c.APIKey = "secret"
	result, err := c.Analyze(context.Background(), strings.NewReader("audio"), 5, Options{TopK: 5, Segments: true})
	if err != nil || len(result.Tags) != 1 || result.Tags[0].Label != "Music" || result.Tags[0].Max != 0.95 {
		t.Fatalf("%+v %v", result, err)
	}
	if result.Version != "0123456789ab" || result.Classes.Mean[0] != 0.9 || result.Timeline.Scores["Music"][0] != 0.9 {
		t.Fatalf("%+v", result)
	}
}
func TestHTTPError(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(429)
		io.WriteString(w, `{"detail":"Model busy"}`)
	}))
	defer s.Close()
	_, err := New(s.URL).Analyze(context.Background(), strings.NewReader("x"), 1, Options{})
	var e *HTTPError
	if !errors.As(err, &e) || e.StatusCode != 429 || e.Detail != "Model busy" {
		t.Fatalf("%v", err)
	}
}
func TestReadyAndModel(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/readyz":
			io.WriteString(w, `{"status":"ready"}`)
		case "/v1/model":
			io.WriteString(w, `{"classes":527,"embedding_dim":2048}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer s.Close()
	c := New(s.URL)
	if err := c.Ready(context.Background()); err != nil {
		t.Fatal(err)
	}
	m, err := c.Model(context.Background())
	if err != nil || m.Classes != 527 {
		t.Fatalf("%+v %v", m, err)
	}
}

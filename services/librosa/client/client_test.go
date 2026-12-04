package client

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestAnalyze checks the request and the decoded answer.
func TestAnalyze(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if r.URL.Path != "/v1/analyze" || r.Method != "POST" || r.Header.Get("Content-Type") != "application/octet-stream" || string(b) != "audio" || r.Header.Get("Authorization") != "Bearer secret" {
			t.Errorf("unexpected request")
		}

		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"engine":"librosa","version":"1.0.1","audio_seconds":3.5,"features":{"bpm":120,"key":null,"mfcc_mean":[1,2]},"data":{"beats":[0.5,1]},"warnings":["w"]}`)
	}))
	defer server.Close()

	c := New(server.URL)
	c.APIKey = "secret"

	r, err := c.Analyze(context.Background(), strings.NewReader("audio"), 5)
	if err != nil {
		t.Fatal(err)
	}

	if r.Features["bpm"] != 120.0 || r.Features["key"] != nil || r.AudioSeconds == nil || *r.AudioSeconds != 3.5 || len(r.Data["beats"].([]any)) != 2 || r.Warnings[0] != "w" {
		t.Fatalf("result = %+v", r)
	}
}

// TestError checks the error answer of the service.
func TestError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "10")
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"code":"busy","message":"analyzer busy"}}`)
	}))
	defer server.Close()

	_, err := New(server.URL).Analyze(context.Background(), strings.NewReader("audio"), 5)

	var e *APIError
	if !errors.As(err, &e) || e.StatusCode != 429 || e.Code != "busy" || e.Message != "analyzer busy" || e.RetryAfter != "10" {
		t.Fatalf("unexpected error: %v", err)
	}
}

// TestReady checks the readiness route and a plain text error.
func TestReady(t *testing.T) {
	ready := false
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/ready" {
			t.Errorf("path = %s", r.URL.Path)
		}

		if !ready {
			http.Error(w, "down", 503)
			return
		}

		io.WriteString(w, `{"status":"ready","engine":"librosa","version":"1.0.1"}`)
	}))
	defer server.Close()

	c := New(server.URL)

	var e *APIError
	if _, err := c.Ready(context.Background()); !errors.As(err, &e) || e.StatusCode != 503 || e.Message != "down" {
		t.Fatalf("unexpected error: %v", err)
	}

	ready = true
	h, err := c.Ready(context.Background())
	if err != nil || h.Status != "ready" || h.Version != "1.0.1" {
		t.Fatalf("health = %+v, err = %v", h, err)
	}
}

// TestNoFeatures rejects an answer of another service.
func TestNoFeatures(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{}`)
	}))
	defer server.Close()

	if _, err := New(server.URL).Analyze(context.Background(), strings.NewReader("audio"), 5); err == nil {
		t.Fatal("no error")
	}
}

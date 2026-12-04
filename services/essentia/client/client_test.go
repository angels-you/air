// SPDX-License-Identifier: MIT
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

// TestAnalyze sends raw bytes with the token and decodes the answer.
func TestAnalyze(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if string(b) != "audio" || r.URL.Path != "/v1/analyze" || r.Header.Get("Authorization") != "Bearer test" || r.Header.Get("Content-Type") != "application/octet-stream" {
			t.Error("invalid request")
		}
		io.WriteString(w, `{"schema_version":2,"provider":"essentia","status":"partial","music":{"rhythm":{"bpm":null,"beat_count":0}},
			"models":{"score_type":"model_output","genres":[{"label":"Rock","score":0.5}],"classifiers":{"mood_happy":{"label":"happy","score":0.2,"classes":{"happy":0.2,"non_happy":0.8}}}},
			"embeddings":[{"type":"audio","model":"m","version":"v","dimensions":2,"normalized":true,"vector":[0.6,0.8]}],
			"warnings":[{"stage":"key","message":"unavailable"}]}`)
	}))
	defer s.Close()

	c, _ := New(s.URL, "test")
	v, e := c.Analyze(context.Background(), strings.NewReader("audio"), 5)
	if e != nil || v.Status != "partial" || v.Music.Rhythm.BPM != nil || v.Models.Genres[0].Label != "Rock" || v.Models.Classifiers["mood_happy"].Classes["non_happy"] != 0.8 || len(v.Embeddings[0].Vector) != 2 {
		t.Fatalf("%+v %v", v, e)
	}
}

// TestSchema refuses an answer of another schema.
func TestSchema(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"schema_version":1,"provider":"essentia","status":"complete"}`)
	}))
	defer s.Close()

	c, _ := New(s.URL, "")
	_, e := c.Analyze(context.Background(), strings.NewReader("x"), 1)
	if e == nil {
		t.Fatal("expected error")
	}
}

// TestBusy keeps the status, the code and Retry-After.
func TestBusy(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "5")
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"code":"busy","message":"busy"}}`)
	}))
	defer s.Close()

	c, _ := New(s.URL, "")
	_, e := c.Analyze(context.Background(), strings.NewReader("x"), 1)
	var ae *APIError
	if !errors.As(e, &ae) || ae.Status != 429 || ae.Code != "busy" || ae.RetryAfter != "5" {
		t.Fatal(e)
	}
}

// TestReady reads the loaded models and the 503 of a service without them.
func TestReady(t *testing.T) {
	ready := true
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/ready" {
			t.Error(r.URL.Path)
		}
		if !ready {
			w.WriteHeader(503)
			io.WriteString(w, `{"error":{"code":"not_ready","message":"no model loaded"}}`)
			return
		}
		io.WriteString(w, `{"status":"ready","version":"2.1-beta6-dev","models":{"extractors":[{"name":"discogs-effnet-bs64-1"}],"heads":[{"name":"mood_happy"}]}}`)
	}))
	defer s.Close()

	c, _ := New(s.URL, "")
	v, e := c.Ready(context.Background())
	if e != nil || v.Models.Extractors[0].Name != "discogs-effnet-bs64-1" || len(v.Models.Heads) != 1 {
		t.Fatalf("%+v %v", v, e)
	}

	ready = false
	_, e = c.Ready(context.Background())
	var ae *APIError
	if !errors.As(e, &ae) || ae.Status != 503 || ae.Code != "not_ready" {
		t.Fatal(e)
	}
}

// TestOversize stops reading a too large answer.
func TestOversize(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"hello":1}`) }))
	defer s.Close()

	c, _ := New(s.URL, "")
	c.MaxResponseBytes = 2
	_, e := c.Health(context.Background())
	if e == nil {
		t.Fatal("expected error")
	}
}

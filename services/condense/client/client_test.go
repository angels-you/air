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

// answer is a cut list of two segments as the service sends it.
const answer = `{"engine":"condense","version":"1.0.0","elapsed_ms":900,"duration":60,"condensed_seconds":30,"ratio":0.5,"tempo":null,"block_seconds":8,"threshold":0.7,
"segments":[{"start":0,"end":20,"group":1,"rank":2,"repeats":1,"covers":20},{"start":20,"end":30,"group":2,"rank":1,"repeats":4,"covers":40}],
"groups":[{"id":1,"repeats":1,"seconds":20,"similarity":1,"members":[{"start":0,"end":20}]},{"id":2,"repeats":4,"seconds":40,"similarity":0.9,"members":[{"start":20,"end":30},{"start":30,"end":40},{"start":40,"end":50},{"start":50,"end":60}]}],
"warnings":["w"]}`

// TestCondense checks the request and the decoded answer.
func TestCondense(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if r.URL.Path != "/v1/condense" || r.Method != "POST" || r.Header.Get("Content-Type") != "application/octet-stream" || string(b) != "audio" || r.Header.Get("Authorization") != "Bearer secret" {
			t.Errorf("unexpected request")
		}

		q := r.URL.Query()
		if q.Get("block_seconds") != "10" || q.Get("threshold") != "0.75" || q.Get("min_keep_seconds") != "45" {
			t.Errorf("query = %s", r.URL.RawQuery)
		}

		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, answer)
	}))
	defer server.Close()

	c := New(server.URL)
	c.APIKey = "secret"

	r, err := c.Condense(context.Background(), strings.NewReader("audio"), 5, Options{BlockSeconds: 10, Threshold: 0.75, MinKeepSeconds: 45})
	if err != nil {
		t.Fatal(err)
	}

	if r.Engine != "condense" || r.Duration != 60 || r.CondensedSeconds != 30 || r.Ratio != 0.5 || r.Tempo != nil || r.BlockSeconds != 8 || len(r.Segments) != 2 || len(r.Groups) != 2 || r.Warnings[0] != "w" {
		t.Fatalf("result = %+v", r)
	}

	s, g := r.Segments[1], r.Groups[1]
	if s.Start != 20 || s.End != 30 || s.Group != 2 || s.Rank != 1 || s.Repeats != 4 || s.Covers != 40 || g.ID != 2 || g.Similarity != 0.9 || len(g.Members) != 4 || g.Members[3].End != 60 {
		t.Fatalf("segment = %+v, group = %+v", s, g)
	}
}

// TestDefaults sends no query for the zero options.
func TestDefaults(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.RawQuery != "" {
			t.Errorf("query = %s", r.URL.RawQuery)
		}

		io.WriteString(w, answer)
	}))
	defer server.Close()

	if _, err := New(server.URL).Condense(context.Background(), strings.NewReader("audio"), -1, Options{}); err != nil {
		t.Fatal(err)
	}
}

// TestError checks the error answer of the service.
func TestError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "10")
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"code":"busy","message":"condenser busy"}}`)
	}))
	defer server.Close()

	_, err := New(server.URL).Condense(context.Background(), strings.NewReader("audio"), 5, Options{})

	var e *APIError
	if !errors.As(err, &e) || e.StatusCode != 429 || e.Code != "busy" || e.Message != "condenser busy" || e.RetryAfter != "10" {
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

		io.WriteString(w, `{"status":"ready","engine":"condense","version":"1.0.0"}`)
	}))
	defer server.Close()

	c := New(server.URL)

	var e *APIError
	if _, err := c.Ready(context.Background()); !errors.As(err, &e) || e.StatusCode != 503 || e.Message != "down" {
		t.Fatalf("unexpected error: %v", err)
	}

	ready = true
	h, err := c.Ready(context.Background())
	if err != nil || h.Status != "ready" || h.Engine != "condense" || h.Version != "1.0.0" {
		t.Fatalf("health = %+v, err = %v", h, err)
	}
}

// TestValid rejects cut lists that break the contract.
func TestValid(t *testing.T) {
	bad := map[string]string{
		"another service":  `{}`,
		"no segments":      `{"duration":10,"segments":[]}`,
		"outside":          `{"duration":10,"segments":[{"start":5,"end":11,"rank":1}]}`,
		"empty segment":    `{"duration":10,"segments":[{"start":5,"end":5,"rank":1}]}`,
		"overlap":          `{"duration":10,"segments":[{"start":0,"end":5,"rank":1},{"start":4,"end":8,"rank":2}]}`,
		"unordered":        `{"duration":10,"segments":[{"start":5,"end":8,"rank":1},{"start":0,"end":4,"rank":2}]}`,
		"repeated rank":    `{"duration":10,"segments":[{"start":0,"end":4,"rank":1},{"start":5,"end":8,"rank":1}]}`,
		"rank out of 1..N": `{"duration":10,"segments":[{"start":0,"end":4,"rank":3}]}`,
	}

	for name, body := range bad {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, body)
		}))

		if _, err := New(server.URL).Condense(context.Background(), strings.NewReader("audio"), 5, Options{}); err == nil {
			t.Errorf("%s: no error", name)
		}

		server.Close()
	}

	// segments that touch are valid
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"duration":10,"segments":[{"start":0,"end":4,"rank":2},{"start":4,"end":10,"rank":1}]}`)
	}))
	defer server.Close()

	if _, err := New(server.URL).Condense(context.Background(), strings.NewReader("audio"), 5, Options{}); err != nil {
		t.Fatal(err)
	}
}

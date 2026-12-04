package whisper

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestTranscribe checks the request and the decoding of the answer.
func TestTranscribe(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.URL.Path != "/v1/transcribe" || r.Header.Get("Authorization") != "Bearer secret" {
			t.Error("wrong request")
		}

		q := r.URL.Query()
		if q.Get("word_timestamps") != "false" || q.Get("vad_filter") != "false" || q.Get("guard") != "false" || q.Get("beam_size") != "3" || q.Get("language") != "ru" {
			t.Errorf("wrong options: %s", r.URL.RawQuery)
		}

		b, _ := io.ReadAll(r.Body)
		if string(b) != "audio" || r.ContentLength != 5 {
			t.Error("wrong body")
		}

		io.WriteString(w, `{"model":"small","available":true,"language":"ru","language_probability":null,"confidence":0.7,
			"text":"привет","word_count":1,"segments":[{"start":0,"end":1,"text":"привет","avg_logprob":-0.3,
			"words":[{"word":"привет","start":0,"end":1,"probability":0.9}]}],
			"dropped":[{"start":5,"end":6,"text":"Редактор субтитров","reason":"boilerplate"}]}`)
	}))
	defer s.Close()

	c := New(s.URL)
	c.APIKey = "secret"

	out, err := c.Transcribe(context.Background(), strings.NewReader("audio"), 5, Options{Language: "ru", BeamSize: 3, NoWords: true, VAD: new(bool), NoGuard: true})
	if err != nil {
		t.Fatal(err)
	}

	if out.Text != "привет" || !out.Available || out.Language == nil || *out.Language != "ru" || out.LanguageProbability != nil {
		t.Fatalf("result: %+v", out)
	}

	seg := out.Segments[0]
	if seg.AvgLogProb == nil || *seg.AvgLogProb != -0.3 || seg.NoSpeechProb != nil || len(seg.Words) != 1 || *seg.Words[0].Probability != 0.9 {
		t.Fatalf("segment: %+v", seg)
	}

	if len(out.Dropped) != 1 || out.Dropped[0].Reason != "boilerplate" {
		t.Fatalf("dropped: %+v", out.Dropped)
	}
}

// TestDefaults sends no query for the zero options.
func TestDefaults(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.RawQuery != "" {
			t.Errorf("query: %s", r.URL.RawQuery)
		}

		io.WriteString(w, `{"model":"small","available":false,"language":null,"text":"","segments":[],"dropped":[]}`)
	}))
	defer s.Close()

	out, err := New(s.URL).Transcribe(context.Background(), strings.NewReader("x"), -1, Options{})
	if err != nil || out.Available || out.Language != nil || out.Confidence != nil {
		t.Fatalf("result=%+v error=%v", out, err)
	}
}

// TestErrors reads the error body of the service.
func TestErrors(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/readyz" {
			w.WriteHeader(503)
			io.WriteString(w, `{"error":{"code":"not_ready","message":"model is loading"}}`)
			return
		}

		w.Header().Set("Retry-After", "5")
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"code":"busy","message":"all inference slots are busy"}}`)
	}))
	defer s.Close()

	var e *APIError

	_, err := New(s.URL).Transcribe(context.Background(), strings.NewReader("x"), -1, Options{})
	if !errors.As(err, &e) || e.StatusCode != 429 || e.Code != "busy" || e.RetryAfter != "5" {
		t.Fatalf("error=%v", err)
	}

	_, err = New(s.URL).Ready(context.Background())
	if !errors.As(err, &e) || e.StatusCode != 503 || e.Code != "not_ready" || e.Message != "model is loading" {
		t.Fatalf("error=%v", err)
	}

	if _, err = New(s.URL).Transcribe(context.Background(), nil, 0, Options{}); err == nil {
		t.Fatal("nil reader accepted")
	}
}

// TestReady reads the loaded model.
func TestReady(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/readyz" {
			t.Error("wrong endpoint")
		}

		io.WriteString(w, `{"status":"ready","model":"small","device":"cpu","compute_type":"int8"}`)
	}))
	defer s.Close()

	out, err := New(s.URL).Ready(context.Background())
	if err != nil || out.Device != "cpu" || out.Model != "small" {
		t.Fatalf("%+v %v", out, err)
	}
}

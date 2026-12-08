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

// TestLanguage checks the request and the answer of the language detection.
func TestLanguage(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.URL.Path != "/v1/language" || r.Header.Get("Authorization") != "Bearer secret" {
			t.Error("wrong request")
		}

		b, _ := io.ReadAll(r.Body)
		if string(b) != "audio" || r.ContentLength != 5 {
			t.Error("wrong body")
		}

		switch r.URL.RawQuery {
		case "segments=2":
			io.WriteString(w, `{"model":"base","compute_type":"int8","available":true,"language":"ru","language_probability":0.93,
				"languages":[{"language":"ru","probability":0.93},{"language":"uk","probability":0.02}],
				"windows":[{"start":60,"end":90,"language":"ru","probability":0.97},{"start":120,"end":150,"language":"ru","probability":0.89}],
				"duration":338.36,"signal_seconds":null,"warnings":[],"processing_ms":2100}`)
		case "":
			io.WriteString(w, `{"model":"base","available":false,"language":null,"language_probability":null,
				"languages":[{"language":"en","probability":0.21}],"windows":[{"start":0,"end":30,"language":"en","probability":0.21}],
				"duration":245.8,"signal_seconds":61.5,"warnings":["the language detection is not confident"],"processing_ms":900}`)
		default:
			t.Errorf("query: %s", r.URL.RawQuery)
		}
	}))
	defer s.Close()

	c := New(s.URL)
	c.APIKey = "secret"

	out, err := c.Language(context.Background(), strings.NewReader("audio"), 5, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !out.Available || out.Language == nil || *out.Language != "ru" || out.LanguageProbability == nil || *out.LanguageProbability != 0.93 {
		t.Fatalf("result: %+v", out)
	}
	if len(out.Windows) != 2 || out.Windows[1].Start != 120 || out.Windows[1].Probability != 0.89 || len(out.Languages) != 2 || out.SignalSeconds != nil || out.ProcessingMS != 2100 {
		t.Fatalf("result: %+v", out)
	}

	// not confident: no language, the candidates stay
	out, err = c.Language(context.Background(), strings.NewReader("audio"), 5, 0)
	if err != nil || out.Available || out.Language != nil || out.LanguageProbability != nil || len(out.Languages) != 1 || out.SignalSeconds == nil || len(out.Warnings) != 1 {
		t.Fatalf("result=%+v error=%v", out, err)
	}

	if _, err = c.Language(context.Background(), nil, 0, 0); err == nil {
		t.Fatal("nil reader accepted")
	}
	if _, err = c.Language(context.Background(), strings.NewReader("x"), 1, 13); err == nil {
		t.Fatal("13 windows accepted")
	}
	if _, err = c.LanguageFile(context.Background(), t.TempDir(), 0); err == nil {
		t.Fatal("a folder accepted")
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

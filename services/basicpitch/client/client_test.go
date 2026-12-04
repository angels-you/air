package basicpitch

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
		q := r.URL.Query()
		if r.Method != "POST" || r.URL.Path != "/v1/transcribe" || q.Get("onset_threshold") != "0.6" || q.Get("frame_threshold") != "" ||
			q.Get("bends") != "true" || q.Get("midi") != "false" || q.Get("notes") != "true" || q.Get("melodia_trick") != "true" ||
			r.Header.Get("Authorization") != "Bearer secret" || r.Header.Get("Content-Type") != "application/octet-stream" {
			t.Errorf("bad request: %v", r)
		}

		b, _ := io.ReadAll(r.Body)
		if string(b) != "audio" {
			t.Errorf("bad body: %q", b)
		}

		io.WriteString(w, `{"model":"basic-pitch-icassp-2022","duration":2.5,"stats":{"note_count":1,"pitch_min_midi":60,"polyphony_mean":null,
			"pitch_class_histogram":[1,0,0,0,0,0,0,0,0,0,0,0],"key_estimate":null},
			"notes":[{"start":0.1,"end":0.6,"pitch":60,"amplitude":0.5,"bends":[0,1]}],"midi_base64":"TVRoZA=="}`)
	}))
	defer s.Close()

	c := New(s.URL)
	c.APIKey = "secret"

	r, err := c.Transcribe(context.Background(), strings.NewReader("audio"), 5, Options{OnsetThreshold: 0.6, Bends: true, NoMIDI: true})
	if err != nil {
		t.Fatal(err)
	}

	if r.Stats.NoteCount != 1 || r.Stats.PitchMinMIDI == nil || *r.Stats.PitchMinMIDI != 60 || r.Stats.PolyphonyMean != nil || r.Stats.KeyEstimate != nil {
		t.Errorf("stats: %+v", r.Stats)
	}
	if len(r.Stats.PitchClassHistogram) != 12 || *r.Stats.PitchClassHistogram[0] != 1 {
		t.Errorf("histogram: %v", r.Stats.PitchClassHistogram)
	}
	if len(r.Notes) != 1 || r.Notes[0].Pitch != 60 || len(r.Notes[0].Bends) != 2 || string(r.MIDI) != "MThd" {
		t.Errorf("notes: %+v midi %q", r.Notes, r.MIDI)
	}
}

// TestOptions rejects values out of range before any request.
func TestOptions(t *testing.T) {
	c := New("http://127.0.0.1:1")

	if _, err := c.Transcribe(context.Background(), strings.NewReader("x"), 1, Options{OnsetThreshold: 2}); err == nil {
		t.Error("onset threshold 2 accepted")
	}
	if _, err := c.Transcribe(context.Background(), nil, 1, Options{}); err == nil {
		t.Error("nil reader accepted")
	}
}

// TestError decodes the error answers.
func TestError(t *testing.T) {
	body := `{"error":{"code":"busy","message":"Model busy"}}`

	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(429)
		io.WriteString(w, body)
	}))
	defer s.Close()

	_, err := New(s.URL).Transcribe(context.Background(), strings.NewReader("x"), 1, Options{})

	var e *Error
	if !errors.As(err, &e) || e.Status != 429 || e.Code != "busy" || e.Message != "Model busy" {
		t.Fatalf("%v", err)
	}

	// not the JSON of the service, a proxy for example
	body = "bad gateway"

	err = New(s.URL).Ready(context.Background())
	if !errors.As(err, &e) || e.Status != 429 || e.Code != "" || e.Message != "bad gateway" {
		t.Fatalf("%v", err)
	}
}

// TestReadyAndModel checks the readiness and model routes.
func TestReadyAndModel(t *testing.T) {
	status := "ready"

	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/readyz":
			io.WriteString(w, `{"status":"`+status+`"}`)
		case "/v1/model":
			io.WriteString(w, `{"model":"basic-pitch-icassp-2022","backend":"onnx","sample_rate":22050}`)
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
	if err != nil || m.SampleRate != 22050 || m.Backend != "onnx" {
		t.Fatalf("%+v %v", m, err)
	}

	status = "loading"
	if err := c.Ready(context.Background()); err == nil {
		t.Fatal("not ready accepted")
	}
}

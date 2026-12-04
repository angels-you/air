package local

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

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	basicpitch "github.com/angels-you/air/services/basicpitch/client"
)

// basicPitchAnswer is a real answer of the service for a 213 s pop track
// with a female vocal (basic-pitch 0.4.0, onnxruntime 1.32.0), notes cut
// to the first three and their bends to four frames; the MIDI holds the
// same three notes.
const basicPitchAnswer = `{"model": "basic-pitch-icassp-2022", "version": "0.4.0", "backend": "onnx", "runtime": "onnxruntime 1.32.0", "sample_rate": 22050, "duration": 213.333, "params": {"onset_threshold": 0.5, "frame_threshold": 0.3, "minimum_note_ms": 127.7, "minimum_frequency": null, "maximum_frequency": null, "melodia_trick": true, "multiple_pitch_bends": false}, "pitch_classes": ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"], "stats": {"note_count": 1250, "notes_per_second": 5.8594, "pitch_min_midi": 27, "pitch_max_midi": 67, "pitch_min_note": "D#1", "pitch_max_note": "G4", "pitch_range_semitones": 40, "pitch_mean_midi": 47.98, "pitch_median_midi": 49, "pitch_std_semitones": 10.52, "pitch_mean_weighted_midi": 48.22, "pitch_class_histogram": [0.0007, 0.1988, 0.01, 0.0615, 0.234, 0.0021, 0.1112, 0.0018, 0.1662, 0.0007, 0.0478, 0.1652], "pitch_class_top": ["E", "C#", "G#"], "register_share": {"low": 0.4254, "mid": 0.5746, "high": 0}, "note_duration_mean": 0.3115, "note_duration_median": 0.2322, "amplitude_mean": 0.4765, "polyphony_mean": 2.172, "polyphony_max": 7, "note_coverage": 0.8403, "pitch_bend_share": 0.1544, "pitch_bend_range_mean_semitones": 0.4051, "key_estimate": {"key": "E", "scale": "major", "correlation": 0.8159, "second_key": "C#", "second_scale": "minor", "second_correlation": 0.799, "method": "krumhansl_schmuckler_on_transcribed_notes"}}, "elapsed_ms": 3516, "notes": [{"start": 0.0116, "end": 0.8011, "pitch": 40, "amplitude": 0.6846, "bends": [1, 1, 1, 1]}, {"start": 0.0116, "end": 0.894, "pitch": 56, "amplitude": 0.5245, "bends": [1, 1, 1, 1]}, {"start": 0.0813, "end": 0.6734, "pitch": 59, "amplitude": 0.5211, "bends": [1, 1, 1, 1]}], "midi_base64": "TVRoZAAAAAYAAQACANxNVHJrAAAAEwD/UQMHoSAA/1gEBAIYCAH/LwBNVHJrAAAAGwDABAWQKFcAOEMfO0KCBDsAOCgAKTgAAf8vAA=="}`

// basicPitchSilence is the real answer for five seconds of silence.
const basicPitchSilence = `{"model": "basic-pitch-icassp-2022", "version": "0.4.0", "backend": "onnx", "runtime": "onnxruntime 1.32.0", "sample_rate": 22050, "duration": 5.0, "params": {"onset_threshold": 0.5, "frame_threshold": 0.3, "minimum_note_ms": 127.7, "minimum_frequency": null, "maximum_frequency": null, "melodia_trick": true, "multiple_pitch_bends": false}, "pitch_classes": ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"], "stats": {"note_count": 0, "notes_per_second": 0.0, "pitch_min_midi": null, "pitch_max_midi": null, "pitch_min_note": null, "pitch_max_note": null, "pitch_range_semitones": null, "pitch_mean_midi": null, "pitch_median_midi": null, "pitch_std_semitones": null, "pitch_mean_weighted_midi": null, "pitch_class_histogram": null, "pitch_class_top": null, "register_share": null, "note_duration_mean": null, "note_duration_median": null, "amplitude_mean": null, "polyphony_mean": null, "polyphony_max": null, "note_coverage": null, "pitch_bend_share": null, "pitch_bend_range_mean_semitones": null, "key_estimate": null}, "notes": [], "elapsed_ms": 140}`

// basicPitchResult decodes a fixture the way the client does.
func basicPitchResult(t *testing.T, text string) *basicpitch.Result {
	t.Helper()

	var r basicpitch.Result
	if err := json.Unmarshal([]byte(text), &r); err != nil {
		t.Fatal(err)
	}

	return &r
}

// TestBasicPitchOutput checks the mapping of a real answer.
func TestBasicPitchOutput(t *testing.T) {
	out := basicPitchOutput(basicPitchResult(t, basicPitchAnswer))
	f := out.Features

	if out.Model != "basic-pitch-icassp-2022" || out.Version != "0.4.0" || out.ElapsedMS != 3516 {
		t.Fatalf("model: %+v", out)
	}
	if out.AudioSeconds == nil || *out.AudioSeconds != 213.333 {
		t.Fatalf("audio seconds: %v", out.AudioSeconds)
	}

	for key, want := range map[string]any{
		"note_count": 1250, "notes_per_second": 5.8594,
		"pitch_min_midi": 27, "pitch_max_midi": 67, "pitch_range_semitones": 40,
		"pitch_min_note": "D#1", "pitch_max_note": "G4",
		"pitch_mean_midi": 47.98, "pitch_median_midi": 49.0,
		"polyphony_mean": 2.172, "polyphony_max": 7, "note_duration_mean": 0.3115,
		"pitch_bend_share": 0.1544, "note_coverage": 0.8403,
	} {
		if f[key] != want {
			t.Errorf("%s = %v (%T), want %v", key, f[key], f[key], want)
		}
	}

	hist, _ := f["pitch_class_histogram"].(map[string]any)
	if len(hist) != 12 || hist["E"] != 0.234 || hist["C"] != 0.0007 {
		t.Errorf("histogram: %v", hist)
	}

	// the key is an estimate with its method, never a plain key
	if _, ok := f["key"]; ok {
		t.Error("features must not carry a plain key")
	}
	key, _ := f["key_estimate_from_notes"].(map[string]any)
	if key["key"] != "E" || key["scale"] != "major" || key["method"] != "krumhansl_schmuckler_on_transcribed_notes" || key["score_type"] != "pearson_correlation" {
		t.Errorf("key estimate: %v", key)
	}

	// nothing large inline
	b, err := json.Marshal(map[string]any{"f": out.Features, "d": out.Data})
	if err != nil || len(b) > 4096 || strings.Contains(string(b), "midi_base64") || strings.Contains(string(b), `"notes"`) {
		t.Errorf("inline size %d, err %v", len(b), err)
	}
	if out.Partial || len(out.Warnings) != 0 || out.Artifacts != nil {
		t.Errorf("unexpected: %+v", out)
	}
}

// TestBasicPitchSilence checks that unknown values are absent, never 0.
func TestBasicPitchSilence(t *testing.T) {
	r := basicPitchResult(t, basicPitchSilence)
	out := basicPitchOutput(r)
	basicPitchFiles(out, r, filepath.Join(t.TempDir(), "artifacts"), 0)

	if out.Features["note_count"] != 0 || out.Features["notes_per_second"] != 0.0 {
		t.Errorf("counts: %v", out.Features)
	}
	for _, key := range []string{"pitch_min_midi", "pitch_mean_midi", "pitch_class_histogram", "polyphony_mean", "pitch_bend_share", "key_estimate_from_notes", "register_share"} {
		if _, ok := out.Features[key]; ok {
			t.Errorf("%s must be absent", key)
		}
	}
	if len(out.Warnings) != 1 || out.Partial || len(out.Artifacts) != 0 {
		t.Errorf("unexpected: %+v", out)
	}
}

// TestBasicPitchService runs ping and run against a fake service.
func TestBasicPitchService(t *testing.T) {
	status, body := 200, basicPitchAnswer

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer secret" {
			t.Errorf("no api key on %s", r.URL.Path)
		}

		switch r.URL.Path {
		case "/readyz":
			if status != 200 {
				w.WriteHeader(status)
				io.WriteString(w, body)
				return
			}
			io.WriteString(w, `{"status":"ready"}`)
		case "/v1/transcribe":
			if b, _ := io.ReadAll(r.Body); string(b) != "RIFFaudio" || r.URL.Query().Get("bends") != "true" || r.URL.Query().Get("midi") != "true" {
				t.Errorf("bad upload %q %s", b, r.URL.RawQuery)
			}
			w.WriteHeader(status)
			io.WriteString(w, body)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	a := NewBasicPitch(ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "secret"})
	ctx := context.Background()

	if a.Name() != "basicpitch" || a.Check() != nil {
		t.Fatal("bad provider")
	}
	if err := a.ping(ctx); err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	wav := filepath.Join(dir, "in.wav")
	if err := os.WriteFile(wav, []byte("RIFFaudio"), 0o600); err != nil {
		t.Fatal(err)
	}

	req := &providers.Request{Dir: dir}
	f := &audio.File{Path: wav, Spec: audio.WAV22Mono, Duration: 213.333}
	f.Spec.Start = 10

	out, err := a.run(ctx, req, f)
	if err != nil {
		t.Fatal(err)
	}

	// both files inside the job folder
	for _, name := range []string{"midi", "notes"} {
		if p := out.Artifacts[name]; !inside(dir, p) || filepath.Dir(p) != filepath.Join(dir, "artifacts") {
			t.Fatalf("artifact %s: %q", name, p)
		}
	}

	midi, _ := os.ReadFile(out.Artifacts["midi"])
	if !strings.HasPrefix(string(midi), "MThd") || len(midi) != 76 {
		t.Errorf("midi file: %d bytes", len(midi))
	}

	var doc struct {
		Count    int               `json:"count"`
		TimeUnit string            `json:"time_unit"`
		Notes    []basicpitch.Note `json:"notes"`
	}
	b, _ := os.ReadFile(out.Artifacts["notes"])
	if err := json.Unmarshal(b, &doc); err != nil {
		t.Fatal(err)
	}

	// times moved by the start of the window
	if doc.Count != 3 || len(doc.Notes) != 3 || doc.Notes[0].Start != 10.0116 || doc.Notes[0].End != 10.8011 || doc.Notes[0].Pitch != 40 || len(doc.Notes[0].Bends) != 4 {
		t.Errorf("notes file: %+v", doc)
	}
	if out.Data["midi_offset"] != 10.0 || out.Partial {
		t.Errorf("data: %v partial %v", out.Data, out.Partial)
	}

	// errors of the service
	for _, c := range []struct {
		status int
		body   string
		code   string
	}{
		{503, `{"error":{"code":"not_ready","message":"Model is not ready"}}`, models.CodeModelUnavailable},
		{429, `{"error":{"code":"busy","message":"Model busy"}}`, models.CodeRateLimited},
		{422, `{"error":{"code":"invalid_audio","message":"Audio cannot be decoded"}}`, models.CodeInvalidAudio},
		{500, `oops`, models.CodeInternal},
	} {
		status, body = c.status, c.body

		_, err := a.run(ctx, req, f)

		var perr *models.ProviderError
		if !errors.As(err, &perr) || perr.Code != c.code {
			t.Errorf("status %d: %v", c.status, err)
		}
	}

	status, body = 503, `{"error":{"code":"not_ready","message":"Model is not ready"}}`
	if err := a.ping(ctx); err == nil {
		t.Error("ping must fail when the model is not loaded")
	}

	// the service is down
	srv.Close()

	var perr *models.ProviderError
	if _, err := a.run(ctx, req, f); !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable {
		t.Errorf("down: %v", err)
	}
}

// TestBasicPitchBadMIDI makes the result partial when the MIDI is not a MIDI file.
func TestBasicPitchBadMIDI(t *testing.T) {
	r := basicPitchResult(t, basicPitchAnswer)
	r.MIDI = []byte("not midi")

	out := basicPitchOutput(r)
	basicPitchFiles(out, r, filepath.Join(t.TempDir(), "artifacts"), 0)

	if !out.Partial || out.Artifacts["midi"] != "" || out.Artifacts["notes"] == "" {
		t.Errorf("unexpected: %+v", out)
	}
}

// TestBasicPitchLive runs a real file through a running service. Only
// with BASICPITCH_LIVE_URL and BASICPITCH_LIVE_FILE (22050 Hz mono wav).
func TestBasicPitchLive(t *testing.T) {
	url, file := os.Getenv("BASICPITCH_LIVE_URL"), os.Getenv("BASICPITCH_LIVE_FILE")
	if url == "" || file == "" {
		t.Skip("BASICPITCH_LIVE_URL and BASICPITCH_LIVE_FILE are not set")
	}

	a := NewBasicPitch(ServiceConfig{Enabled: true, URL: url, APIKey: os.Getenv("BASICPITCH_API_KEY")})
	ctx := context.Background()

	if err := a.ping(ctx); err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()

	out, err := a.run(ctx, &providers.Request{Dir: dir}, &audio.File{Path: file, Spec: audio.WAV22Mono})
	if err != nil {
		t.Fatal(err)
	}

	b, _ := json.Marshal(map[string]any{"features": out.Features, "data": out.Data, "warnings": out.Warnings})
	t.Logf("%s", b)

	for name, p := range out.Artifacts {
		s, err := os.Stat(p)
		if err != nil || s.Size() == 0 || !inside(dir, p) {
			t.Errorf("artifact %s: %v", name, err)
			continue
		}
		t.Logf("%s: %s, %d bytes", name, filepath.Base(p), s.Size())
	}

	if n, _ := out.Features["note_count"].(int); n > 0 && len(out.Artifacts) != 2 {
		t.Errorf("artifacts: %v", out.Artifacts)
	}
}

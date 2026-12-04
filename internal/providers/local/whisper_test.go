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
	whisper "github.com/angels-you/air/services/whisper/client"
)

// whisperAnswer is a real answer of the service (model small, track
// non-ai-russian-female-vocal), cut to two lines and two dropped segments.
const whisperAnswer = `{
 "model": "small", "version": "faster-whisper 1.2.1, ctranslate2 4.9.1, weights 536b0662742c",
 "device": "cpu", "compute_type": "int8", "task": "transcribe",
 "available": true, "language": "ru", "language_probability": 0.9522,
 "languages": [{"language": "ru", "probability": 0.9522}, {"language": "km", "probability": 0.02}, {"language": "en", "probability": 0.0078}],
 "duration": 338.36, "speech_seconds": null, "vocal_seconds": 191.76,
 "text": "Блеги остывших звезд.\nЧистая хирия.",
 "confidence": 0.67, "avg_logprob": -0.4746, "no_speech_prob": 0.8784, "compression_ratio": 1.444,
 "word_probability": 0.7208, "low_confidence_words": 0.1863, "word_count": 204,
 "segments": [
  {"id": 9, "start": 109.62, "end": 114.66, "text": "Блеги остывших звезд.", "avg_logprob": -0.414, "no_speech_prob": 0.9451,
   "compression_ratio": 1.472, "temperature": 0, "confidence": 0.6887,
   "words": [{"word": "Блеги", "start": 109.62, "end": 111.18, "probability": 0.4381},
             {"word": "остывших", "start": 111.18, "end": 112.76, "probability": 0.9388},
             {"word": "звезд.", "start": 112.76, "end": 114.66, "probability": 0.776}]},
  {"id": 13, "start": 134.1, "end": 136.9, "text": "Чистая хирия.", "avg_logprob": -0.414, "no_speech_prob": 0.9451,
   "compression_ratio": 1.472, "temperature": 0, "confidence": 0.7429,
   "words": [{"word": "Чистая", "start": 134.1, "end": 135.5, "probability": 0.9499},
             {"word": "хирия.", "start": 135.5, "end": 136.9, "probability": 0.7199}]}
 ],
 "dropped": [
  {"start": 6.18, "end": 8.98, "text": "ПОЗИТИВНАЯ МУЗЫКА", "reason": "annotation", "avg_logprob": -0.8764, "no_speech_prob": 0.5741, "compression_ratio": 0.805},
  {"start": 336.94, "end": 338.34, "text": "Редактор субтитров Н.Закомолдина", "reason": "boilerplate", "avg_logprob": -0.3588, "no_speech_prob": 0.8023, "compression_ratio": 1.156}
 ],
 "warnings": [], "processing_ms": 88381
}`

// whisperEmpty is the real answer for the instrumental track non-ai-no-vocals.
const whisperEmpty = `{
 "model": "small", "version": "faster-whisper 1.2.1, ctranslate2 4.9.1, weights 536b0662742c",
 "device": "cpu", "compute_type": "int8", "task": "transcribe",
 "available": false, "language": null, "language_probability": null,
 "languages": [{"language": "jw", "probability": 0.2059}, {"language": "en", "probability": 0.184}],
 "duration": 245.832, "speech_seconds": null, "vocal_seconds": 0, "text": "",
 "confidence": null, "avg_logprob": null, "no_speech_prob": null, "compression_ratio": null,
 "word_probability": null, "low_confidence_words": null, "word_count": 0,
 "segments": [], "dropped": [], "warnings": [], "processing_ms": 37572
}`

// whisperResult decodes a fixture the way the client does.
func whisperResult(t *testing.T, answer string) *whisper.Result {
	t.Helper()

	var r whisper.Result
	err := json.Unmarshal([]byte(answer), &r)
	if err != nil {
		t.Fatal(err)
	}

	return &r
}

// TestWhisperOutput maps a real answer and runs it through parse.
func TestWhisperOutput(t *testing.T) {
	cfg := WhisperConfig{ServiceConfig: ServiceConfig{Model: "small"}, ComputeType: "int8"}
	out := whisperOutput(whisperResult(t, whisperAnswer), cfg)

	if out.Model != "small" || !strings.Contains(out.Version, "weights 536b0662742c") || out.ElapsedMS != 88381 || out.Partial || len(out.Warnings) != 0 {
		t.Fatalf("%+v", out)
	}
	if out.AudioSeconds == nil || *out.AudioSeconds != 338.36 {
		t.Fatal("audio seconds", out.AudioSeconds)
	}

	// features: scalars only, unknown values absent
	f := out.Features
	if f["lyrics_available"] != true || f["language"] != "ru" || f["language_probability"] != 0.9522 || f["lyrics_confidence"] != 0.67 ||
		f["words"] != 204 || f["lines"] != 2 || f["dropped_lines"] != 2 || f["vocal_seconds"] != 191.76 || f["vocal_ratio"] != 0.567 ||
		f["avg_logprob"] != -0.4746 || f["word_probability"] != 0.7208 || f["low_confidence_words"] != 0.1863 {
		t.Fatalf("features: %+v", f)
	}
	if _, ok := f["speech_seconds"]; ok {
		t.Fatal("speech_seconds without VAD")
	}

	// data: the measures of the lines and what was dropped, without texts
	lines := out.Data["lines"].([]any)
	line := lines[0].(map[string]any)
	if len(lines) != 2 || line["avg_logprob"] != -0.414 || line["no_speech_prob"] != 0.9451 || line["confidence"] != 0.6887 || line["text"] != nil {
		t.Fatalf("lines: %+v", lines)
	}

	dropped := out.Data["dropped"].([]any)
	first := dropped[0].(map[string]any)
	if len(dropped) != 2 || first["reason"] != "annotation" || first["start"] != 6.18 || first["text"] != nil {
		t.Fatalf("dropped: %+v", dropped)
	}
	if r := out.Data["dropped_reasons"].(map[string]any); r["annotation"] != 1 || r["boilerplate"] != 1 {
		t.Fatalf("reasons: %+v", r)
	}
	if l := out.Data["languages"].([]any); len(l) != 3 || l[0].(map[string]any)["language"] != "ru" {
		t.Fatalf("languages: %+v", l)
	}

	// the data survives the sanitizer of the provider result
	raw, err := json.Marshal(providers.Sanitize(dropLarge(out.Data)))
	if err != nil || !strings.Contains(string(raw), `"compute_type":"int8"`) || strings.Contains(string(raw), "МУЗЫКА") {
		t.Fatalf("%s %v", raw, err)
	}

	// typed lyrics, times shifted by the window offset
	r := &models.ProviderResult{}
	parse(r, out, "whisper", "sha", 10)

	l := r.Out.Lyrics
	if l == nil || !l.Available || l.Language != "ru" || l.Provider != "whisper" || l.Model != "small" ||
		l.Text != "Блеги остывших звезд.\nЧистая хирия." || *l.Confidence != 0.67 || *l.LanguageProb != 0.9522 {
		t.Fatalf("lyrics: %+v", l)
	}
	if len(l.Segments) != 2 || l.Segments[0].Start != 119.62 || l.Segments[0].End != 124.66 || len(l.Segments[0].Words) != 3 {
		t.Fatalf("segments: %+v", l.Segments)
	}
	if w := l.Segments[1].Words[1]; w.Word != "хирия." || w.Start != 145.5 || *w.Probability != 0.7199 {
		t.Fatalf("word: %+v", w)
	}
}

// TestWhisperNoLyrics maps the answer for an instrumental: nothing is claimed.
func TestWhisperNoLyrics(t *testing.T) {
	out := whisperOutput(whisperResult(t, whisperEmpty), WhisperConfig{ServiceConfig: ServiceConfig{Model: "medium"}, ComputeType: "float16"})

	f := out.Features
	if f["lyrics_available"] != false || f["lines"] != 0 || len(f) != 3 {
		t.Fatalf("features: %+v", f)
	}
	if out.Data["languages"] != nil || out.Data["dropped"] != nil || out.Data["lines"] != nil {
		t.Fatalf("data: %+v", out.Data)
	}

	// the container runs another model and compute type than configured
	if len(out.Warnings) != 2 || !strings.Contains(out.Warnings[0], "WHISPER_MODEL is medium") {
		t.Fatalf("warnings: %v", out.Warnings)
	}

	r := &models.ProviderResult{}
	parse(r, out, "whisper", "sha", 0)

	l := r.Out.Lyrics
	if l == nil || l.Available || l.Text != "" || l.Language != "" || l.Confidence != nil || l.LanguageProb != nil || len(l.Segments) != 0 {
		t.Fatalf("lyrics: %+v", l)
	}
}

// TestWhisperService checks ping and run against a fake container.
func TestWhisperService(t *testing.T) {
	mode := "ok"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer secret" {
			t.Error("no api key")
		}

		switch {
		case r.URL.Path == "/readyz" && mode == "loading":
			w.WriteHeader(503)
			io.WriteString(w, `{"error":{"code":"not_ready","message":"model is loading"}}`)
		case r.URL.Path == "/readyz":
			io.WriteString(w, `{"status":"ready","model":"small","device":"cpu","compute_type":"int8"}`)
		case r.URL.Path != "/v1/transcribe" || r.Method != http.MethodPost:
			t.Errorf("request: %s %s", r.Method, r.URL.Path)
		case mode == "busy":
			w.WriteHeader(429)
			io.WriteString(w, `{"error":{"code":"busy","message":"all inference slots are busy"}}`)
		case mode == "invalid":
			w.WriteHeader(422)
			io.WriteString(w, `{"error":{"code":"invalid_audio","message":"unsupported, invalid or empty audio"}}`)
		case mode == "short":
			w.WriteHeader(422)
			io.WriteString(w, `{"error":{"code":"too_short","message":"audio is shorter than 1 s"}}`)
		case mode == "down":
			w.WriteHeader(503)
			io.WriteString(w, `{"error":{"code":"not_ready","message":"model is loading"}}`)
		case mode == "crash":
			w.WriteHeader(500)
			io.WriteString(w, `{"error":{"code":"internal","message":"inference failed"}}`)
		default:
			body, _ := io.ReadAll(r.Body)
			if string(body) != "RIFF-wav" || r.URL.Query().Get("language") != "ru" {
				t.Errorf("upload: %q %s", body, r.URL.RawQuery)
			}
			io.WriteString(w, whisperAnswer)
		}
	}))
	defer srv.Close()

	path := filepath.Join(t.TempDir(), "audio_16000_mono.wav")
	os.WriteFile(path, []byte("RIFF-wav"), 0o600)
	file := &audio.File{Path: path, Spec: audio.WAV16Mono, Duration: 338.36}

	a := NewWhisper(WhisperConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "secret", Model: "small"}, ComputeType: "int8", VocalsOnly: true, Language: "ru"})
	if a.Name() != "whisper" || a.Check() != nil || a.Info().Audio[0] != audio.WAV16Mono || len(a.Info().After) != 1 || a.Info().After[0] != "demucs" {
		t.Fatalf("%+v", a.Info())
	}

	ctx := context.Background()
	if err := a.ping(ctx); err != nil {
		t.Fatal(err)
	}

	out, err := a.run(ctx, &providers.Request{}, file)
	if err != nil || out.Features["language"] != "ru" || out.Data["lyrics"] == nil {
		t.Fatalf("%+v %v", out, err)
	}

	mode = "loading"
	if err = a.ping(ctx); err == nil || !strings.Contains(err.Error(), "model is loading") {
		t.Fatal("ping while loading:", err)
	}

	for m, code := range map[string]string{
		"busy": models.CodeRateLimited, "invalid": models.CodeInvalidAudio, "short": models.CodeTooShort,
		"down": models.CodeModelUnavailable, "crash": models.CodeInternal,
	} {
		mode = m

		var perr *models.ProviderError
		_, err = a.run(ctx, &providers.Request{}, file)
		if !errors.As(err, &perr) || perr.Code != code {
			t.Fatalf("%s: %v", m, err)
		}
	}

	// the container is gone: a transport error, retryable
	srv.Close()

	var perr *models.ProviderError
	_, err = a.run(ctx, &providers.Request{}, file)
	if !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable {
		t.Fatalf("closed: %v", err)
	}
}

func TestWhisperSkipsWithoutVocals(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			t.Errorf("the service was called for a track without vocals: %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"status":"ready","model":"small","device":"cpu","compute_type":"int8"}`)
	}))
	defer srv.Close()

	a := NewWhisper(WhisperConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL}, VocalsOnly: true})

	results := providers.NewResults()
	results.Put(&models.ProviderResult{Provider: "demucs", Status: models.StatusComplete, Features: map[string]any{"vocals_detected": false}, Out: &models.Outputs{}})

	r, err := a.Analyze(context.Background(), &providers.Request{Results: results})
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != models.StatusSkipped || r.Error == nil || r.Error.Code != models.CodeNoVocals {
		t.Fatalf("result = %s %+v", r.Status, r.Error)
	}

	// vocals heard, or demucs absent: no skip
	results.Put(&models.ProviderResult{Provider: "demucs", Status: models.StatusComplete, Features: map[string]any{"vocals_detected": true}, Out: &models.Outputs{}})
	if err := NoVocals(&providers.Request{Results: results}); err != nil {
		t.Fatal(err)
	}
	if err := NoVocals(&providers.Request{Results: providers.NewResults()}); err != nil {
		t.Fatal(err)
	}
}

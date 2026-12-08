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

	a := NewWhisper(WhisperConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "secret", Model: "small"}, ComputeType: "int8", VocalsOnly: true, Language: "ru", Mode: WhisperTranscribe})
	if a.Name() != "whisper" || a.Check() != nil || a.Info().Audio[0].Name() != audio.WAV16Mono.Name() || len(a.Info().After) != 1 || a.Info().After[0] != "demucs" {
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

// whisperLanguageAnswer is a real answer of POST /v1/language (model base,
// track non-ai-russian-female-vocal, the full mix).
const whisperLanguageAnswer = `{"model":"base","version":"faster-whisper 1.2.1, ctranslate2 4.9.1, weights ebe41f70d5b6",
 "device":"cpu","compute_type":"int8","available":true,"language":"ru","language_probability":0.7349,
 "languages":[{"language":"ru","probability":0.7349},{"language":"be","probability":0.0439},{"language":"en","probability":0.0348},{"language":"ja","probability":0.0249},{"language":"la","probability":0.0193}],
 "windows":[{"start":270.0,"end":300.0,"language":"ru","probability":0.6212},{"start":240.0,"end":270.0,"language":"ru","probability":0.8106},{"start":120.0,"end":150.0,"language":"ru","probability":0.7731}],
 "duration":338.36,"signal_seconds":null,"warnings":[],"processing_ms":1514}`

// whisperLanguageEmpty is the real answer for the instrumental track
// non-ai-no-vocals: whisper names a language, not a confident one.
const whisperLanguageEmpty = `{"model":"base","version":"faster-whisper 1.2.1, ctranslate2 4.9.1, weights ebe41f70d5b6",
 "device":"cpu","compute_type":"int8","available":false,"language":null,"language_probability":null,
 "languages":[{"language":"en","probability":0.3462},{"language":"ro","probability":0.1117},{"language":"jw","probability":0.0944},{"language":"nn","probability":0.0734},{"language":"pt","probability":0.058}],
 "windows":[{"start":180.0,"end":210.0,"language":"en","probability":0.3003},{"start":240.0,"end":245.832,"language":"en","probability":0.5842},{"start":90.0,"end":120.0,"language":"ro","probability":0.221}],
 "duration":245.832,"signal_seconds":null,"warnings":["the language detection is not confident"],"processing_ms":1487}`

// whisperDetected decodes a language fixture the way the client does.
func whisperDetected(t *testing.T, answer string) *whisper.Language {
	t.Helper()

	var r whisper.Language
	err := json.Unmarshal([]byte(answer), &r)
	if err != nil {
		t.Fatal(err)
	}

	return &r
}

// TestWhisperLanguageOutput maps a real answer of the language mode: the
// language reaches the lyrics without any words.
func TestWhisperLanguageOutput(t *testing.T) {
	out := whisperLanguage(whisperDetected(t, whisperLanguageAnswer), WhisperConfig{ServiceConfig: ServiceConfig{Model: "base"}, ComputeType: "int8"})

	if out.Model != "base" || !strings.Contains(out.Version, "weights ebe41f70d5b6") || out.ElapsedMS != 1514 || out.Partial || len(out.Warnings) != 0 {
		t.Fatalf("%+v", out)
	}

	// the audio the model listened to: three windows of 30 s, not the track
	if out.AudioSeconds == nil || *out.AudioSeconds != 90 {
		t.Fatal("audio seconds", out.AudioSeconds)
	}

	f := out.Features
	if f["mode"] != "language" || f["lyrics_available"] != false || f["language_detected"] != true || f["language"] != "ru" ||
		f["language_probability"] != 0.7349 || f["language_windows"] != 3 || len(f) != 6 {
		t.Fatalf("features: %+v", f)
	}

	windows := out.Data["windows"].([]any)
	if w := windows[1].(map[string]any); len(windows) != 3 || w["start"] != 240.0 || w["end"] != 270.0 || w["language"] != "ru" || w["probability"] != 0.8106 {
		t.Fatalf("windows: %+v", windows)
	}
	if l := out.Data["languages"].([]any); len(l) != 5 || l[1].(map[string]any)["language"] != "be" {
		t.Fatalf("languages: %+v", l)
	}
	if out.Data["mode"] != "language" || out.Data["compute_type"] != "int8" || out.Data["lines"] != nil {
		t.Fatalf("data: %+v", out.Data)
	}

	r := &models.ProviderResult{}
	parse(r, out, "whisper", "sha", 0)

	l := r.Out.Lyrics
	if l == nil || l.Available || l.Text != "" || l.Language != "ru" || len(l.Languages) != 1 || l.Languages[0] != "ru" ||
		l.LanguageProb == nil || *l.LanguageProb != 0.7349 || l.Confidence != nil || len(l.Segments) != 0 || l.Provider != "whisper" || l.Model != "base" {
		t.Fatalf("lyrics: %+v", l)
	}
}

// TestWhisperLanguageNotConfident maps the answer for an instrumental:
// no language is claimed, the windows stay for the record.
func TestWhisperLanguageNotConfident(t *testing.T) {
	out := whisperLanguage(whisperDetected(t, whisperLanguageEmpty), WhisperConfig{ServiceConfig: ServiceConfig{Model: "small"}, ComputeType: "int8"})

	f := out.Features
	if f["mode"] != "language" || f["lyrics_available"] != false || f["language_detected"] != false || f["language_windows"] != 3 || len(f) != 4 {
		t.Fatalf("features: %+v", f)
	}
	if out.Data["lyrics"] != nil || out.Data["languages"] != nil || len(out.Data["windows"].([]any)) != 3 {
		t.Fatalf("data: %+v", out.Data)
	}
	if out.AudioSeconds == nil || round3(*out.AudioSeconds) != 65.832 {
		t.Fatal("audio seconds", out.AudioSeconds)
	}

	// the warning of the service, and the container runs another model
	if len(out.Warnings) != 2 || out.Warnings[0] != "the language detection is not confident" || !strings.Contains(out.Warnings[1], "WHISPER_MODEL is small") {
		t.Fatalf("warnings: %v", out.Warnings)
	}

	r := &models.ProviderResult{}
	parse(r, out, "whisper", "sha", 0)
	if r.Out.Lyrics != nil {
		t.Fatalf("lyrics: %+v", r.Out.Lyrics)
	}
}

// TestWhisperLanguageService: the default mode asks for the language and
// never for a transcription.
func TestWhisperLanguageService(t *testing.T) {
	var queries []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/readyz":
			io.WriteString(w, `{"status":"ready","model":"base","device":"cpu","compute_type":"int8"}`)
		case r.URL.Path != "/v1/language" || r.Method != http.MethodPost:
			t.Errorf("request: %s %s", r.Method, r.URL.Path)
		default:
			body, _ := io.ReadAll(r.Body)
			if string(body) != "RIFF-wav" {
				t.Errorf("upload: %q", body)
			}
			queries = append(queries, r.URL.RawQuery)
			io.WriteString(w, whisperLanguageAnswer)
		}
	}))
	defer srv.Close()

	path := filepath.Join(t.TempDir(), "audio_16000_mono.wav")
	os.WriteFile(path, []byte("RIFF-wav"), 0o600)
	file := &audio.File{Path: path, Spec: audio.WAV16Mono, Duration: 338.36}
	ctx := context.Background()

	// the language set for transcriptions is not sent: there is nothing to force
	for mode, query := range map[string]string{"": "", "language": "segments=2"} {
		cfg := WhisperConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL, Model: "base"}, VocalsOnly: true, Language: "ru", Mode: mode}
		if mode != "" {
			cfg.Windows = 2
		}

		a := NewWhisper(cfg)
		if after := a.Info().After; len(after) != 3 || after[0] != "demucs" || after[1] != "essentia" || after[2] != "condense" {
			t.Fatalf("after: %v", after)
		}

		queries = nil
		out, err := a.run(ctx, &providers.Request{}, file)
		if err != nil || out.Features["language"] != "ru" || out.Features["mode"] != "language" || len(out.Warnings) != 0 {
			t.Fatalf("%+v %v", out, err)
		}
		if len(queries) != 1 || queries[0] != query {
			t.Fatalf("mode %q: queries %v", mode, queries)
		}
	}

	// an unknown mode is the language mode with a warning
	a := NewWhisper(WhisperConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL}, Mode: "lyrics"})
	out, err := a.run(ctx, &providers.Request{}, file)
	if err != nil || len(out.Warnings) != 1 || !strings.Contains(out.Warnings[0], `WHISPER_MODE is "lyrics"`) {
		t.Fatalf("%+v %v", out, err)
	}

	// the whole provider result: the lyrics have the language and their source
	b := NewWhisper(WhisperConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL}})
	b.input = func(context.Context, *providers.Request, *Service) (*audio.File, string, error) {
		return file, "original", nil
	}

	r, err := b.Analyze(ctx, &providers.Request{Results: providers.NewResults()})
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != models.StatusComplete || r.Out.Lyrics == nil || r.Out.Lyrics.Language != "ru" || r.Out.Lyrics.Available || r.Out.Lyrics.Source != "original" ||
		*r.AudioSeconds != 90 || r.Features["language_probability"] != 0.7349 || r.Data["lyrics"] != nil {
		t.Fatalf("result: %+v lyrics %+v", r, r.Out.Lyrics)
	}

	// errors of the service are mapped as in the transcribe mode
	srv.Close()

	var perr *models.ProviderError
	_, err = a.run(ctx, &providers.Request{}, file)
	if !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable {
		t.Fatalf("closed: %v", err)
	}
}

// TestWhisperInstrumental: the language mode is skipped when essentia
// heard no voice and demucs gave no verdict.
func TestWhisperInstrumental(t *testing.T) {
	essentia := func(f map[string]any) *providers.Request {
		results := providers.NewResults()
		results.Put(&models.ProviderResult{Provider: "essentia", Status: models.StatusComplete, Features: f, Out: &models.Outputs{}})
		return &providers.Request{Results: results}
	}

	// the measured instrumental: instrumental 0.96, a voice in none of it
	req := essentia(map[string]any{"instrumentalness": 0.96, "voice_share": 0.0})
	var perr *models.ProviderError
	if err := Instrumental(req, WhisperInstrumentalSkip); !errors.As(err, &perr) || perr.Code != models.CodeNoVocals {
		t.Fatalf("instrumental not skipped: %v", err)
	}

	for name, r := range map[string]*providers.Request{
		"vocals":        essentia(map[string]any{"instrumentalness": 0.37, "voice_share": 0.6}),
		"rare vocals":   essentia(map[string]any{"instrumentalness": 0.93, "voice_share": 0.12}),
		"under limit":   essentia(map[string]any{"instrumentalness": 0.89}),
		"no classifier": essentia(map[string]any{"danceability": 0.9}),
		"no essentia":   {Results: providers.NewResults()},
		"no results":    {},
	} {
		if err := Instrumental(r, WhisperInstrumentalSkip); err != nil {
			t.Errorf("%s: skipped: %v", name, err)
		}
	}

	// switched off, and no share from the service: the score alone decides
	if err := Instrumental(req, 0); err != nil {
		t.Errorf("limit 0: %v", err)
	}
	if err := Instrumental(essentia(map[string]any{"instrumentalness": 0.95}), 0.9); err == nil {
		t.Error("no share: not skipped")
	}

	// demucs separated the track and heard vocals: its measure wins
	req.Results.Put(&models.ProviderResult{Provider: "demucs", Status: models.StatusComplete, Features: map[string]any{"vocals_detected": true}, Out: &models.Outputs{}})
	if err := Instrumental(req, WhisperInstrumentalSkip); err != nil {
		t.Errorf("demucs heard vocals: %v", err)
	}

	// through the provider: skipped without a call
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			t.Errorf("the service was called for an instrumental: %s", r.URL.Path)
		}
		io.WriteString(w, `{"status":"ready","model":"base","device":"cpu","compute_type":"int8"}`)
	}))
	defer srv.Close()

	req = essentia(map[string]any{"instrumentalness": 0.96, "voice_share": 0.0})
	cfg := WhisperConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL}, InstrumentalSkip: WhisperInstrumentalSkip}

	r, err := NewWhisper(cfg).Analyze(context.Background(), req)
	if err != nil || r.Status != models.StatusSkipped || r.Error == nil || r.Error.Code != models.CodeNoVocals || !strings.Contains(r.Error.Message, "essentia") {
		t.Fatalf("result = %+v %v", r, err)
	}

	// the transcribe mode does not wait for essentia: it runs as before
	cfg.Mode = WhisperTranscribe
	if after := NewWhisper(cfg).Info().After; len(after) != 1 || after[0] != "demucs" {
		t.Fatalf("transcribe after: %v", after)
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

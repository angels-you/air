package local

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	whisper "github.com/angels-you/air/services/whisper/client"
)

// The modes of the whisper provider.
const (
	// WhisperLanguage detects the language of the vocals from a few 30 s
	// windows: seconds, no words. The default.
	WhisperLanguage = "language"

	// WhisperTranscribe transcribes the whole track: the lyrics with timed
	// lines and words, most of a minute on CPU.
	WhisperTranscribe = "transcribe"

	// WhisperInstrumentalSkip is the default of WHISPER_INSTRUMENTAL_SKIP.
	// The voice/instrumental classifier of essentia gave 0.96 for an
	// instrumental track and 0.15..0.37 for tracks with vocals.
	WhisperInstrumentalSkip = 0.9

	// whisperVoiceShare is the share of the track where essentia hears a
	// voice under which a track counts as without one.
	whisperVoiceShare = 0.05
)

// WhisperConfig are the WHISPER_* keys.
type WhisperConfig struct {
	ServiceConfig
	ComputeType string `env:"COMPUTE_TYPE"`
	VocalsOnly  bool   `env:"VOCALS_ONLY"` // the vocals stem when demucs ran
	Language    string `env:"LANGUAGE"`    // transcribe mode: ISO 639 code to force, empty: detect

	// Mode is language (default, also when empty) or transcribe.
	Mode string `env:"MODE"`

	// Windows is how many 30 s windows the language mode listens to;
	// 0: the default of the service (WHISPER_LANGUAGE_WINDOWS there, 3).
	Windows int `env:"LANGUAGE_WINDOWS"`

	// InstrumentalSkip is the instrumentalness of essentia (0..1) from
	// which the language mode is not run when demucs gave no verdict;
	// 0: never skipped on essentia.
	InstrumentalSkip float64 `env:"INSTRUMENTAL_SKIP"`
}

// mode is the configured mode and whether it was a known one.
func (a WhisperConfig) mode() (string, bool) {
	switch a.Mode {
	case "", WhisperLanguage:
		return WhisperLanguage, true
	case WhisperTranscribe:
		return WhisperTranscribe, true
	}

	return WhisperLanguage, false
}

// NewWhisper is the whisper service (services/whisper).
//
// In the language mode (the default) it answers the language of the
// vocals from a few of the loudest 30 s windows, without the words: the
// lyrics of the report then carry the language with available=false and
// no text. It waits for demucs and essentia when they are planned, and is
// skipped when they found no voice: whisper names a language for any
// sound, and the language of music without a voice means nothing. The
// service gets the whole file and picks its windows itself, so in this
// mode it gets the condensed version when there is one: a repeated
// chorus is then not picked twice. The windows are reported in seconds
// of the track.
//
// The transcribe mode always reads the whole track or the whole stem:
// lyrics are every line, the repeated ones too.
//
// In the transcribe mode it answers the lyrics with timed lines and
// words. It never completes lines; an instrumental gives lyrics with
// available=false.
func NewWhisper(cfg WhisperConfig) *Service {
	c := whisper.New(cfg.URL)
	c.APIKey = cfg.APIKey
	if cfg.Timeout > 0 {
		c.HTTP.Timeout = cfg.Timeout
	}

	mode, known := cfg.mode()

	s := &Service{
		name: "whisper", cfg: cfg.ServiceConfig, verified: true,
		caps:  []models.Capability{models.CapabilityLyrics},
		spec:  audio.WAV16Mono,
		after: []string{"demucs"},
		input: func(ctx context.Context, req *providers.Request, s *Service) (*audio.File, string, error) {
			if err := NoVocals(req); err != nil {
				return nil, "", err
			}

			return Vocals(ctx, req, s.spec, cfg.VocalsOnly)
		},
		ping: func(ctx context.Context) error {
			_, err := c.Ready(ctx)
			return err
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			res, err := c.TranscribeFile(ctx, f.Path, whisper.Options{Language: cfg.Language})
			if err != nil {
				return nil, whisperFailure(ctx, err)
			}

			return whisperOutput(res, cfg), nil
		},
	}

	if mode == WhisperTranscribe {
		return s
	}

	// essentia is cheap next to a separation and the job waits for it anyway
	s.after = []string{"demucs", "essentia", providers.Condense}
	s.input = func(ctx context.Context, req *providers.Request, s *Service) (*audio.File, string, error) {
		if err := NoVocals(req); err != nil {
			return nil, "", err
		}
		if err := Instrumental(req, cfg.InstrumentalSkip); err != nil {
			return nil, "", err
		}

		return VocalsCondensed(ctx, req, s.name, s.spec, cfg.VocalsOnly)
	}
	s.run = func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
		res, err := c.LanguageFile(ctx, f.Path, cfg.Windows)
		if err != nil {
			return nil, whisperFailure(ctx, err)
		}

		out := whisperLanguage(res, cfg)
		if windows, ok := out.Data["windows"].([]any); ok && f.Condensed() {
			out.Data["windows"] = trackSpans(windows, f)
		}
		if !known {
			out.Warnings = append(out.Warnings, fmt.Sprintf("WHISPER_MODE is %q, not language or transcribe: language is used", cfg.Mode))
		}

		return out, nil
	}

	return s
}

// Instrumental is the skip of the language detection when essentia heard
// no voice: its voice/instrumental classifier says instrumental with at
// least limit, and a voice wins in almost none of the track. nil when
// limit is 0, when essentia did not run, and when demucs separated the
// track: its measure of the vocals stem is the direct one (NoVocals).
func Instrumental(req *providers.Request, limit float64) error {
	if limit <= 0 || req == nil || req.Results == nil {
		return nil
	}

	if d := req.Results.Useful("demucs"); d != nil {
		if _, ok := d.Features["vocals_detected"].(bool); ok {
			return nil
		}
	}

	r := req.Results.Useful("essentia")
	if r == nil {
		return nil
	}

	score, ok := num(r.Features["instrumentalness"])
	if !ok || score < limit {
		return nil
	}

	// a track with rare vocals is "instrumental" on average: the share tells
	if share, ok := num(r.Features["voice_share"]); ok && share > whisperVoiceShare {
		return nil
	}

	return models.NewError(models.CodeNoVocals, fmt.Sprintf("essentia heard no voice in the track (instrumental %.2f): language detection not run", score), false, nil)
}

// whisperFailure maps an error of the client.
func whisperFailure(ctx context.Context, err error) error {
	var e *whisper.APIError
	if errors.As(err, &e) {
		return Failure(e.StatusCode, e.Code, e.Message)
	}

	if errors.Is(err, context.DeadlineExceeded) || errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return Failure(0, "timeout", err.Error())
	}

	return Failure(0, "", err.Error())
}

// whisperOutput maps the answer of the service: the lyrics for parse, the
// aggregates as features and the per line measures as data.
func whisperOutput(res *whisper.Result, cfg WhisperConfig) *Output {
	out := &Output{
		Model:     res.Model,
		Version:   res.Version,
		ElapsedMS: res.ProcessingMS,
		Features:  map[string]any{"lyrics_available": res.Available},
		Data:      map[string]any{},
		Warnings:  append([]string(nil), res.Warnings...),
	}

	if res.Duration > 0 {
		out.AudioSeconds = &res.Duration
	}

	out.Warnings = append(out.Warnings, whisperMismatch(cfg, res.Model, res.ComputeType)...)

	// lyrics in the shape of parse
	lyrics := map[string]any{"text": res.Text}
	if res.Available {
		if res.Language != nil && *res.Language != "" {
			lyrics["language"] = *res.Language
		}
		whisperSet(lyrics, "language_probability", res.LanguageProbability)
		whisperSet(lyrics, "confidence", res.Confidence)
	}

	segments := make([]any, 0, len(res.Segments))
	lines := make([]any, 0, len(res.Segments))
	for _, s := range res.Segments {
		seg := map[string]any{"start": s.Start, "end": s.End, "text": s.Text}

		words := make([]any, 0, len(s.Words))
		for _, w := range s.Words {
			word := map[string]any{"start": w.Start, "end": w.End, "word": w.Word}
			whisperSet(word, "probability", w.Probability)
			words = append(words, word)
		}
		if len(words) > 0 {
			seg["words"] = words
		}
		segments = append(segments, seg)

		// the measures of the line, without its text
		line := map[string]any{"start": s.Start, "end": s.End}
		whisperSet(line, "confidence", s.Confidence)
		whisperSet(line, "avg_logprob", s.AvgLogProb)
		whisperSet(line, "no_speech_prob", s.NoSpeechProb)
		whisperSet(line, "compression_ratio", s.CompressionRatio)
		whisperSet(line, "temperature", s.Temperature)
		lines = append(lines, line)
	}
	lyrics["segments"] = segments
	out.Data["lyrics"] = lyrics

	if len(lines) > 0 {
		out.Data["lines"] = lines
	}

	// what the hallucination guards removed: when and why, never the text
	if len(res.Dropped) > 0 {
		dropped := make([]any, 0, len(res.Dropped))
		reasons := map[string]any{}
		for _, d := range res.Dropped {
			item := map[string]any{"start": d.Start, "end": d.End, "reason": d.Reason}
			whisperSet(item, "avg_logprob", d.AvgLogProb)
			whisperSet(item, "no_speech_prob", d.NoSpeechProb)
			whisperSet(item, "compression_ratio", d.CompressionRatio)
			dropped = append(dropped, item)

			n, _ := reasons[d.Reason].(int)
			reasons[d.Reason] = n + 1
		}
		out.Data["dropped"] = dropped
		out.Data["dropped_reasons"] = reasons
	}

	// candidates of the language detection; they mean nothing without words
	if res.Available && len(res.Languages) > 0 {
		list := make([]any, 0, len(res.Languages))
		for _, l := range res.Languages {
			if l.Language == "" || math.IsNaN(l.Probability) || math.IsInf(l.Probability, 0) {
				continue
			}
			list = append(list, map[string]any{"language": l.Language, "probability": l.Probability})
		}
		out.Data["languages"] = list
	}

	out.Data["task"] = res.Task
	out.Data["device"] = res.Device
	out.Data["compute_type"] = res.ComputeType

	// aggregates
	f := out.Features
	f["lines"] = len(res.Segments)
	f["dropped_lines"] = len(res.Dropped)
	if res.Available {
		f["words"] = res.WordCount
		f["vocal_seconds"] = round3(res.VocalSeconds)
		if res.Language != nil && *res.Language != "" {
			f["language"] = *res.Language
		}
		if res.Duration > 0 {
			f["vocal_ratio"] = round3(math.Min(1, res.VocalSeconds/res.Duration))
		}
		if res.VocalSeconds > 0 && res.WordCount > 0 {
			f["words_per_minute"] = round3(float64(res.WordCount) / res.VocalSeconds * 60)
		}
		whisperSet(f, "language_probability", res.LanguageProbability)
		whisperSet(f, "lyrics_confidence", res.Confidence)
		whisperSet(f, "avg_logprob", res.AvgLogProb)
		whisperSet(f, "no_speech_prob", res.NoSpeechProb)
		whisperSet(f, "compression_ratio", res.CompressionRatio)
		whisperSet(f, "word_probability", res.WordProbability)
		whisperSet(f, "low_confidence_words", res.LowWords)
	}
	whisperSet(f, "speech_seconds", res.SpeechSeconds)
	whisperSet(f, "signal_seconds", res.SignalSeconds)

	return out
}

// whisperMismatch says when the container runs another model or compute
// type than the configured one: the container owns the model.
func whisperMismatch(cfg WhisperConfig, model, compute string) []string {
	var out []string
	if cfg.Model != "" && model != "" && cfg.Model != model {
		out = append(out, fmt.Sprintf("the service runs model %s, WHISPER_MODEL is %s", model, cfg.Model))
	}
	if cfg.ComputeType != "" && compute != "" && cfg.ComputeType != compute {
		out = append(out, fmt.Sprintf("the service runs compute type %s, WHISPER_COMPUTE_TYPE is %s", compute, cfg.ComputeType))
	}

	return out
}

// whisperLanguage maps the answer of the language detection. The lyrics
// carry the language and no text, so the report says which language the
// vocals are in without claiming words; nothing is claimed when the
// detection was not confident.
func whisperLanguage(res *whisper.Language, cfg WhisperConfig) *Output {
	out := &Output{
		Model:     res.Model,
		Version:   res.Version,
		ElapsedMS: res.ProcessingMS,
		Features:  map[string]any{"mode": WhisperLanguage, "lyrics_available": false, "language_detected": false},
		Data:      map[string]any{"mode": WhisperLanguage, "device": res.Device, "compute_type": res.ComputeType},
		Warnings:  append([]string(nil), res.Warnings...),
	}

	out.Warnings = append(out.Warnings, whisperMismatch(cfg, res.Model, res.ComputeType)...)

	// the windows that were listened to: the audio the model processed
	var seconds float64
	windows := make([]any, 0, len(res.Windows))
	for _, w := range res.Windows {
		if w.End <= w.Start || math.IsNaN(w.Probability) || math.IsInf(w.Probability, 0) {
			continue
		}

		seconds += w.End - w.Start
		windows = append(windows, map[string]any{"start": w.Start, "end": w.End, "language": w.Language, "probability": w.Probability})
	}
	out.AudioSeconds = &seconds
	out.Data["windows"] = windows

	f := out.Features
	f["language_windows"] = len(windows)
	whisperSet(f, "signal_seconds", res.SignalSeconds)

	if !res.Available || res.Language == nil || *res.Language == "" {
		return out
	}

	f["language_detected"] = true
	f["language"] = *res.Language
	whisperSet(f, "language_probability", res.LanguageProbability)

	// lyrics in the shape of parse: a language, no words
	lyrics := map[string]any{"text": "", "language": *res.Language, "segments": []any{}}
	whisperSet(lyrics, "language_probability", res.LanguageProbability)
	out.Data["lyrics"] = lyrics

	list := make([]any, 0, len(res.Languages))
	for _, l := range res.Languages {
		if l.Language == "" || math.IsNaN(l.Probability) || math.IsInf(l.Probability, 0) {
			continue
		}
		list = append(list, map[string]any{"language": l.Language, "probability": l.Probability})
	}
	if len(list) > 0 {
		out.Data["languages"] = list
	}

	return out
}

// whisperSet sets m[key] when the value is known and finite: unknown is absent, never 0.
func whisperSet(m map[string]any, key string, v *float64) {
	if v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
		return
	}

	m[key] = *v
}

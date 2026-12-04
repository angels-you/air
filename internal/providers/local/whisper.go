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

// WhisperConfig are the WHISPER_* keys.
type WhisperConfig struct {
	ServiceConfig
	ComputeType string `env:"COMPUTE_TYPE"`
	VocalsOnly  bool   `env:"VOCALS_ONLY"` // the vocals stem when demucs ran
	Language    string `env:"LANGUAGE"`    // ISO 639 code to force, empty: detect
}

// NewWhisper is the whisper service (services/whisper): the lyrics with
// timed lines and words. It never completes lines; an instrumental gives
// lyrics with available=false.
func NewWhisper(cfg WhisperConfig) *Service {
	c := whisper.New(cfg.URL)
	c.APIKey = cfg.APIKey
	if cfg.Timeout > 0 {
		c.HTTP.Timeout = cfg.Timeout
	}

	return &Service{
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

	// the container owns the model: say when it is not the configured one
	if cfg.Model != "" && res.Model != "" && cfg.Model != res.Model {
		out.Warnings = append(out.Warnings, fmt.Sprintf("the service runs model %s, WHISPER_MODEL is %s", res.Model, cfg.Model))
	}
	if cfg.ComputeType != "" && res.ComputeType != "" && cfg.ComputeType != res.ComputeType {
		out.Warnings = append(out.Warnings, fmt.Sprintf("the service runs compute type %s, WHISPER_COMPUTE_TYPE is %s", res.ComputeType, cfg.ComputeType))
	}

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

// whisperSet sets m[key] when the value is known and finite: unknown is absent, never 0.
func whisperSet(m map[string]any, key string, v *float64) {
	if v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
		return
	}

	m[key] = *v
}

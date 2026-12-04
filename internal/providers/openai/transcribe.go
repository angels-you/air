package openai

import (
	"context"
	"strings"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/local"
	"github.com/angels-you/air/models"
)

// transcribeSpec is the upload: mono mp3 at 64 kbit/s keeps 30 minutes
// under the 25 MB limit of the endpoint.
var transcribeSpec = audio.Spec{Codec: "mp3", SampleRate: 22050, Channels: 1, Bitrate: 64}

// maxUpload is the documented file limit.
const maxUpload = 25 << 20

// Transcribe is openai_transcribe: the Audio Transcriptions api on the
// vocals stem when demucs made one, else the original. Only whisper-1
// returns timed segments (verbose_json); other models return the text.
// Missing lines are never completed.
type Transcribe struct {
	cfg    Config
	client *providers.Client
}

// NewTranscribe is the provider.
func NewTranscribe(cfg Config, observer providers.HTTPObserver) *Transcribe {
	return &Transcribe{cfg: cfg, client: cfg.client("openai_transcribe", observer)}
}

// Name of the provider.
func (a *Transcribe) Name() string { return "openai_transcribe" }

// Version of the adapter.
func (a *Transcribe) Version() string { return "1.0.0" }

// Enabled by OPENAI_ENABLED and OPENAI_TRANSCRIBE_ENABLED.
func (a *Transcribe) Enabled() bool { return a.cfg.Enabled && a.cfg.TranscribeEnabled }

// Capabilities of the provider.
func (a *Transcribe) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityLyrics}
}

// Info of the provider.
func (a *Transcribe) Info() providers.Info {
	return providers.Info{
		Kind:       models.KindAPI,
		Stage:      providers.StageAnalyze,
		After:      []string{"demucs"},
		Audio:      []audio.Spec{transcribeSpec},
		SendsAudio: true,
		Verified:   true,
		Timeout:    a.cfg.TranscribeTimeout,
	}
}

// Check needs the key and the model.
func (a *Transcribe) Check() error {
	return a.cfg.check(a.cfg.TranscribeModel, "OPENAI_TRANSCRIBE_MODEL")
}

// Estimate is the audio time of one request.
func (a *Transcribe) Estimate(req *providers.Request) (string, *models.Usage) {
	return a.cfg.TranscribeModel, &models.Usage{AudioSeconds: req.Duration(), Requests: 1}
}

// verbose reports a model with timed segments.
func (a *Transcribe) verbose() bool {
	return a.cfg.TranscribeModel == "whisper-1"
}

// transcription is the json or verbose_json answer.
type transcription struct {
	Text      string  `json:"text"`
	Language  string  `json:"language"`
	Duration  float64 `json:"duration"`
	Languages []struct {
		Code string `json:"code"`
	} `json:"languages"`
	Segments []struct {
		Start        float64 `json:"start"`
		End          float64 `json:"end"`
		Text         string  `json:"text"`
		AvgLogprob   float64 `json:"avg_logprob"`
		NoSpeechProb float64 `json:"no_speech_prob"`
	} `json:"segments"`
	Usage *struct {
		Type              string  `json:"type"`
		InputTokens       int64   `json:"input_tokens"`
		OutputTokens      int64   `json:"output_tokens"`
		Seconds           float64 `json:"seconds"`
		InputTokenDetails struct {
			AudioTokens int64 `json:"audio_tokens"`
		} `json:"input_token_details"`
	} `json:"usage"`
}

// Analyze uploads the audio.
func (a *Transcribe) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	f, source, err := local.Vocals(ctx, req, transcribeSpec, a.cfg.TranscribeVocals)
	if err != nil {
		return nil, err
	}

	if f.Size > maxUpload {
		return providers.Skip(a, models.StatusSkipped, models.CodeFileTooLarge, "the audio is larger than the 25 MB limit"), nil
	}

	format := "json"
	fields := [][2]string{{"model", a.cfg.TranscribeModel}}
	if a.verbose() {
		format = "verbose_json"
		fields = append(fields, [2]string{"timestamp_granularities[]", "segment"})
	}
	fields = append(fields, [2]string{"response_format", format})

	form := &providers.Form{Fields: fields, FileField: "file", FileName: "audio.mp3", FilePath: f.Path, FileMIME: "audio/mpeg"}
	call := providers.Call{
		Build:    form.Request(a.cfg.endpoint("/audio/transcriptions"), a.cfg.headers()),
		Classify: classify,
	}

	resp, perr := a.client.Do(ctx, call)
	if perr != nil {
		return nil, perr
	}

	var out transcription
	if perr := providers.Decode(resp.Body, &out); perr != nil {
		return nil, perr
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = a.cfg.TranscribeModel
	r.AudioSeconds = providers.Seconds(f.Duration)
	r.Segments = []models.AnalyzedSegment{{Start: 0, End: f.Duration, Label: source}}

	u := &models.Usage{AudioSeconds: f.Duration, Requests: 1}
	if out.Usage != nil {
		switch out.Usage.Type {
		case "tokens":
			u.InputTokens = out.Usage.InputTokens
			u.OutputTokens = out.Usage.OutputTokens
			u.AudioInputTokens = out.Usage.InputTokenDetails.AudioTokens
		case "duration":
			u.AudioSeconds = out.Usage.Seconds
		}
	}
	r.Usage = u

	l := &models.Lyrics{
		Provider:  a.Name(),
		Model:     a.cfg.TranscribeModel,
		Source:    source,
		Text:      strings.TrimSpace(out.Text),
		Language:  out.Language,
		Languages: []string{},
		Segments:  []models.LyricsSegment{},
	}

	for _, x := range out.Languages {
		if x.Code != "" {
			l.Languages = append(l.Languages, x.Code)
		}
	}
	if l.Language == "" && len(l.Languages) > 0 {
		l.Language = l.Languages[0]
	}

	// timed segments without the likely hallucinations of silence
	for _, s := range out.Segments {
		if s.NoSpeechProb > 0.6 && s.AvgLogprob < -1 {
			continue
		}

		if t := strings.TrimSpace(s.Text); t != "" {
			l.Segments = append(l.Segments, models.LyricsSegment{Start: s.Start, End: s.End, Text: t})
		}
	}

	l.Available = l.Text != ""
	r.Ensure().Lyrics = l

	if !l.Available {
		r.Warn("no words recognized")
	}

	return r, nil
}

// Package reccobeats extracts Spotify-scale audio features with the
// ReccoBeats upload analysis (POST /v1/analysis/audio-features). The api
// analyzes only the first 30 seconds of a file of at most 5 MB, so AIR
// sends a 30 second mp3 clip of the middle of the track and records the
// window. Audio leaves: the policy decides.
package reccobeats

import (
	"context"
	"encoding/json"
	"strings"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// Config are the RECCOBEATS_* keys.
type Config struct {
	Enabled  bool          `env:"ENABLED"`
	APIKey   string        `env:"API_KEY"` // sent when set; public docs mention none
	BaseURL  string        `env:"BASE_URL"`
	Window   string        `env:"WINDOW"` // middle, chorus, start
	Timeout  time.Duration `env:"TIMEOUT"`
	Insecure bool          `env:"INSECURE"`
}

// Defaults of the specification.
func (a *Config) Defaults() {
	a.BaseURL = "https://api.reccobeats.com"
	a.Window = "middle"
	a.Timeout = 60 * time.Second
}

// maxSize is the documented upload limit.
const maxSize = 5 << 20

// ReccoBeats is the provider.
type ReccoBeats struct {
	cfg    Config
	client *providers.Client
}

// New is the provider.
func New(cfg Config, observer providers.HTTPObserver) *ReccoBeats {
	c := providers.NewClient("reccobeats", 2, false, cfg.Insecure)
	c.Observer = observer

	return &ReccoBeats{cfg: cfg, client: c}
}

// Name of the provider.
func (a *ReccoBeats) Name() string { return "reccobeats" }

// Version of the adapter.
func (a *ReccoBeats) Version() string { return "1.0.0" }

// Enabled by RECCOBEATS_ENABLED.
func (a *ReccoBeats) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *ReccoBeats) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityTempo, models.CapabilityMood}
}

// Info: the response field names are not verified on a live answer.
func (a *ReccoBeats) Info() providers.Info {
	return providers.Info{
		Kind: models.KindAPI, Stage: providers.StageAnalyze, After: []string{"allinone"},
		SendsAudio: true, Verified: false, Timeout: a.cfg.Timeout,
	}
}

// Estimate is one request.
func (a *ReccoBeats) Estimate(req *providers.Request) (string, *models.Usage) {
	return "*", &models.Usage{Requests: 1}
}

// features of the answer: the Spotify-style names.
var features = []string{"acousticness", "danceability", "energy", "instrumentalness", "liveness", "speechiness", "valence"}

// Analyze uploads the clip.
func (a *ReccoBeats) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	var structure []models.Section
	if r := req.Results.Useful("allinone"); r != nil && r.Out != nil {
		structure = r.Out.Structure
	}

	w := audio.Windows(req.Duration(), a.cfg.Window, 30, 1, structure)
	spec := audio.Spec{Codec: "mp3", Channels: 2, Bitrate: 128}
	if len(w) > 0 && w[0].Label != audio.WindowFull {
		spec.Start, spec.Duration = w[0].Start, w[0].End-w[0].Start
	}

	f, err := req.Prep.Get(ctx, spec)
	if err != nil {
		return nil, err
	}

	if f.Size > maxSize {
		return providers.Skip(a, models.StatusSkipped, models.CodeFileTooLarge, "the clip is larger than 5 MB"), nil
	}

	headers := map[string]string{}
	if a.cfg.APIKey != "" {
		headers["x-api-key"] = a.cfg.APIKey
	}

	form := &providers.Form{FileField: "audioFile", FileName: "clip.mp3", FilePath: f.Path, FileMIME: "audio/mpeg"}
	resp, perr := a.client.Do(ctx, providers.Call{
		Build: form.Request(strings.TrimRight(a.cfg.BaseURL, "/")+"/v1/analysis/audio-features", headers),
	})
	if perr != nil {
		return nil, perr
	}

	var out map[string]any
	if err := json.Unmarshal(resp.Body, &out); err != nil {
		return nil, models.NewError(models.CodeBadResponse, "the answer is not json", false, err)
	}

	// the values may be wrapped in an object
	if inner, ok := out["content"].(map[string]any); ok {
		out = inner
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = "audio-features"
	r.AudioSeconds = providers.Seconds(f.Duration)
	r.Segments = []models.AnalyzedSegment{{Start: spec.Start, End: spec.Start + f.Duration, Label: "clip"}}
	r.Usage = &models.Usage{Requests: 1, AudioSeconds: f.Duration}
	r.Features = map[string]any{"features_scale": "unit", "method": "reccobeats_audio_features"}

	found := 0
	for _, k := range features {
		if v, ok := out[k].(float64); ok {
			r.Features[k] = v
			found++
		}
	}

	if v, ok := out["tempo"].(float64); ok && v > 0 {
		r.Features["bpm"] = v
		found++
	}

	if v, ok := out["loudness"].(float64); ok {
		r.Features["loudness_db"] = v
	}

	if found == 0 {
		return nil, models.NewError(models.CodeBadResponse, "the answer has none of the expected features", false, nil)
	}

	r.Warn("features of a 30 s clip (%.0f-%.0f s), not of the whole track", spec.Start, spec.Start+f.Duration)
	return r, nil
}

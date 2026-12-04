// Package audd identifies released music with AudD: a short clip of the
// track is uploaded (audio leaves: the policy decides, never for
// unreleased music without unreleased_allowed).
package audd

import (
	"context"
	"strconv"
	"strings"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// Config are the AUDD_* keys.
type Config struct {
	Enabled  bool          `env:"ENABLED"`
	APIKey   string        `env:"API_KEY"`
	BaseURL  string        `env:"BASE_URL"`
	Seconds  float64       `env:"CLIP_SECONDS"` // the documented limit is about 25 s
	Timeout  time.Duration `env:"TIMEOUT"`
	Insecure bool          `env:"INSECURE"`
}

// Defaults of the provider.
func (a *Config) Defaults() {
	a.BaseURL = "https://api.audd.io/"
	a.Seconds = 20
	a.Timeout = 60 * time.Second
}

// AudD is the provider.
type AudD struct {
	cfg    Config
	client *providers.Client
}

// New is the provider.
func New(cfg Config, observer providers.HTTPObserver) *AudD {
	c := providers.NewClient("audd", 2, false, cfg.Insecure)
	c.Observer = observer

	return &AudD{cfg: cfg, client: c}
}

// Name of the provider.
func (a *AudD) Name() string { return "audd" }

// Version of the adapter.
func (a *AudD) Version() string { return "1.0.0" }

// Enabled by AUDD_ENABLED.
func (a *AudD) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *AudD) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityRecognition, models.CapabilityMetadata}
}

// Info: from search summaries of the docs: unverified.
func (a *AudD) Info() providers.Info {
	return providers.Info{Kind: models.KindAPI, Stage: providers.StageAnalyze, SendsAudio: true, Verified: false, Timeout: a.cfg.Timeout}
}

// Check needs the token.
func (a *AudD) Check() error {
	if strings.TrimSpace(a.cfg.APIKey) == "" {
		return models.NewError(models.CodeMissingCredentials, "AUDD_API_KEY is not set", false, nil)
	}

	return nil
}

// Estimate is one request.
func (a *AudD) Estimate(req *providers.Request) (string, *models.Usage) {
	return "*", &models.Usage{Requests: 1}
}

// answer of the api.
type answer struct {
	Status string `json:"status"`
	Error  *struct {
		Code    int    `json:"error_code"`
		Message string `json:"error_message"`
	} `json:"error"`
	Result *struct {
		Artist      string `json:"artist"`
		Title       string `json:"title"`
		Album       string `json:"album"`
		ReleaseDate string `json:"release_date"`
		Label       string `json:"label"`
		Timecode    string `json:"timecode"`
		SongLink    string `json:"song_link"`
	} `json:"result"`
}

// Analyze uploads a clip from the middle of the track.
func (a *AudD) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	w := audio.Windows(req.Duration(), audio.WindowMiddle, a.cfg.Seconds, 1, nil)
	spec := audio.Spec{Codec: "mp3", Channels: 1, Bitrate: 128}
	if len(w) > 0 && w[0].Label != audio.WindowFull {
		spec.Start, spec.Duration = w[0].Start, w[0].End-w[0].Start
	}

	f, err := req.Prep.Get(ctx, spec)
	if err != nil {
		return nil, err
	}

	form := &providers.Form{
		Fields:    [][2]string{{"api_token", a.cfg.APIKey}},
		FileField: "file", FileName: "clip.mp3", FilePath: f.Path, FileMIME: "audio/mpeg",
	}

	resp, perr := a.client.Do(ctx, providers.Call{Build: form.Request(a.cfg.BaseURL, nil)})
	if perr != nil {
		return nil, perr
	}

	var out answer
	if perr := providers.Decode(resp.Body, &out); perr != nil {
		return nil, perr
	}

	if out.Status == "error" && out.Error != nil {
		code := models.CodeProviderError
		switch out.Error.Code {
		case 900, 901:
			code = models.CodeInvalidCredentials
		case 902:
			code = models.CodeInsufficientCredits
		}
		return nil, models.NewError(code, "audd error "+strconv.Itoa(out.Error.Code)+": "+providers.Cut(out.Error.Message, 200), false, nil)
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = "audd"
	r.AudioSeconds = providers.Seconds(f.Duration)
	r.Segments = []models.AnalyzedSegment{{Start: spec.Start, End: spec.Start + f.Duration, Label: "clip"}}
	r.Usage = &models.Usage{Requests: 1, AudioSeconds: f.Duration}

	rec := &models.Recognition{Matched: false}
	if res := out.Result; res != nil && res.Title != "" {
		rec = &models.Recognition{
			Matched: true, Artist: res.Artist, Title: res.Title, Album: res.Album,
			ReleaseDate: res.ReleaseDate, Label: res.Label, Links: map[string]string{},
		}
		if res.SongLink != "" {
			rec.Links["song_link"] = res.SongLink
		}
		if s := seconds(res.Timecode); s != nil {
			rec.Offset = s
		}
	}

	r.Ensure().Recognition = rec
	return r, nil
}

// seconds parses mm:ss.
func seconds(tc string) *float64 {
	parts := strings.Split(tc, ":")
	total := 0.0
	for _, p := range parts {
		v, err := strconv.ParseFloat(p, 64)
		if err != nil {
			return nil
		}
		total = total*60 + v
	}

	if len(parts) == 0 || tc == "" {
		return nil
	}

	return &total
}

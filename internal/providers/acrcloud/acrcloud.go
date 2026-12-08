// Package acrcloud identifies released music with the ACRCloud
// Identification API (protocol v1, HMAC-SHA1 signature): a short clip is
// uploaded, so audio leaves the service.
package acrcloud

import (
	"context"
	"crypto/hmac"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// Config are the ACRCLOUD_* keys.
type Config struct {
	Enabled      bool          `env:"ENABLED"`
	Host         string        `env:"HOST"`
	AccessKey    string        `env:"ACCESS_KEY"`
	AccessSecret string        `env:"ACCESS_SECRET"`
	Seconds      float64       `env:"CLIP_SECONDS"`
	Timeout      time.Duration `env:"TIMEOUT"`
	Insecure     bool          `env:"INSECURE"` // http to a mock host: tests only
}

// Defaults of the provider.
func (a *Config) Defaults() {
	a.Seconds = 12
	a.Timeout = 60 * time.Second
}

// ACRCloud is the provider.
type ACRCloud struct {
	cfg    Config
	client *providers.Client
	now    func() time.Time
}

// New is the provider.
func New(cfg Config, observer providers.HTTPObserver) *ACRCloud {
	c := providers.NewClient("acrcloud", 2, false, cfg.Insecure)
	c.Observer = observer

	return &ACRCloud{cfg: cfg, client: c, now: time.Now}
}

// Name of the provider.
func (a *ACRCloud) Name() string { return "acrcloud" }

// Version of the adapter.
func (a *ACRCloud) Version() string { return "1.0.0" }

// Enabled by ACRCLOUD_ENABLED.
func (a *ACRCloud) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *ACRCloud) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityRecognition, models.CapabilityMetadata}
}

// Info: from search summaries of the docs: unverified.
func (a *ACRCloud) Info() providers.Info {
	return providers.Info{Kind: models.KindAPI, Stage: providers.StageAnalyze, SendsAudio: true, Verified: false, Timeout: a.cfg.Timeout}
}

// Check needs the host and both keys.
func (a *ACRCloud) Check() error {
	if a.cfg.Host == "" || a.cfg.AccessKey == "" || a.cfg.AccessSecret == "" {
		return models.NewError(models.CodeMissingCredentials, "ACRCLOUD_HOST, ACRCLOUD_ACCESS_KEY and ACRCLOUD_ACCESS_SECRET are required", false, nil)
	}

	if strings.ContainsAny(a.cfg.Host, "/:@ ") {
		return models.NewError(models.CodeMissingCredentials, "ACRCLOUD_HOST must be a host name", false, nil)
	}

	return nil
}

// Estimate is one request.
func (a *ACRCloud) Estimate(req *providers.Request) (string, *models.Usage) {
	return "*", &models.Usage{Requests: 1}
}

// Sign is the v1 signature of a request at timestamp.
func Sign(secret, accessKey, dataType, timestamp string) string {
	s := "POST\n/v1/identify\n" + accessKey + "\n" + dataType + "\n1\n" + timestamp
	m := hmac.New(sha1.New, []byte(secret))
	m.Write([]byte(s))

	return base64.StdEncoding.EncodeToString(m.Sum(nil))
}

// answer of the api.
type answer struct {
	Status struct {
		Code int    `json:"code"`
		Msg  string `json:"msg"`
	} `json:"status"`
	Metadata struct {
		Music []struct {
			ACRID   string `json:"acrid"`
			Title   string `json:"title"`
			Artists []struct {
				Name string `json:"name"`
			} `json:"artists"`
			Album struct {
				Name string `json:"name"`
			} `json:"album"`
			Label        string          `json:"label"`
			ReleaseDate  string          `json:"release_date"`
			PlayOffsetMS *float64        `json:"play_offset_ms"`
			Score        *float64        `json:"score"`
			ExternalIDs  json.RawMessage `json:"external_ids"`
		} `json:"music"`
	} `json:"metadata"`
}

// Analyze uploads a clip from the middle of the track.
func (a *ACRCloud) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	w := audio.Windows(req.Duration(), audio.WindowMiddle, a.cfg.Seconds, 1, nil)
	spec := audio.Spec{Codec: "mp3", Channels: 1, Bitrate: 128}
	if len(w) > 0 && w[0].Label != audio.WindowFull {
		spec.Start, spec.Duration = w[0].Start, w[0].End-w[0].Start
	}

	f, err := req.Prep.Get(ctx, spec)
	if err != nil {
		return nil, err
	}

	scheme := "https://"
	if a.cfg.Insecure {
		scheme = "http://"
	}

	// a fresh timestamp and signature for every attempt
	build := func(ctx context.Context) (*http.Request, error) {
		ts := strconv.FormatInt(a.now().Unix(), 10)
		form := &providers.Form{
			Fields: [][2]string{
				{"access_key", a.cfg.AccessKey},
				{"sample_bytes", strconv.FormatInt(f.Size, 10)},
				{"timestamp", ts},
				{"signature", Sign(a.cfg.AccessSecret, a.cfg.AccessKey, "audio", ts)},
				{"data_type", "audio"},
				{"signature_version", "1"},
			},
			FileField: "sample", FileName: "sample.mp3", FilePath: f.Path, FileMIME: "audio/mpeg",
		}
		return form.Request(scheme+a.cfg.Host+"/v1/identify", nil)(ctx)
	}

	resp, perr := a.client.Do(ctx, providers.Call{Build: build})
	if perr != nil {
		return nil, perr
	}

	var out answer
	if perr := providers.Decode(resp.Body, &out); perr != nil {
		return nil, perr
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = "identify/v1"
	r.AudioSeconds = providers.Seconds(f.Duration)
	r.Segments = []models.AnalyzedSegment{{Start: spec.Start, End: spec.Start + f.Duration, Label: "clip"}}
	r.Usage = &models.Usage{Requests: 1, AudioSeconds: f.Duration}

	switch out.Status.Code {
	case 0:
	case 1001:
		r.Ensure().Recognition = &models.Recognition{Matched: false}
		return r, nil
	case 3001, 3014:
		return nil, models.NewError(models.CodeInvalidCredentials, "acrcloud: "+providers.Cut(out.Status.Msg, 200), false, nil)
	case 3003, 3015: // request count limit, requests per second limit
		return nil, models.NewError(models.CodeRateLimited, "acrcloud: "+providers.Cut(out.Status.Msg, 200), false, nil)
	default:
		return nil, models.NewError(models.CodeProviderError, "acrcloud status "+strconv.Itoa(out.Status.Code)+": "+providers.Cut(out.Status.Msg, 200), false, nil)
	}

	rec := &models.Recognition{Matched: false}
	for _, m := range out.Metadata.Music {
		if m.Title == "" {
			continue
		}

		var names []string
		for _, ar := range m.Artists {
			names = append(names, ar.Name)
		}

		rec = &models.Recognition{
			Matched: true, Title: m.Title, Artist: strings.Join(names, ", "), Album: m.Album.Name,
			Label: m.Label, ReleaseDate: m.ReleaseDate, Score: m.Score, ScoreType: "acrcloud_score",
			IDs: map[string]string{"acrcloud": m.ACRID},
		}

		if m.PlayOffsetMS != nil {
			v := *m.PlayOffsetMS / 1000
			rec.Offset = &v
		}

		rec.ISRC, rec.UPC = externalIDs(m.ExternalIDs)
		break
	}

	r.Ensure().Recognition = rec
	return r, nil
}

// externalIDs reads isrc and upc that may be strings or lists.
func externalIDs(raw json.RawMessage) (isrc, upc string) {
	var m map[string]json.RawMessage
	if json.Unmarshal(raw, &m) != nil {
		return
	}

	one := func(v json.RawMessage) string {
		var s string
		if json.Unmarshal(v, &s) == nil {
			return s
		}

		var list []string
		if json.Unmarshal(v, &list) == nil && len(list) > 0 {
			return list[0]
		}

		return ""
	}

	return one(m["isrc"]), one(m["upc"])
}

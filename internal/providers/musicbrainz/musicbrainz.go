// Package musicbrainz enriches the metadata from MusicBrainz WS/2: the
// recording of the ISRC (the job or a recognition result), else a search
// by artist and title. Only metadata leaves; never audio. MusicBrainz
// allows about one request a second per client and needs a User-Agent
// with a contact.
package musicbrainz

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// Config are the MUSICBRAINZ_* keys.
type Config struct {
	Enabled   bool          `env:"ENABLED"`
	UserAgent string        `env:"USER_AGENT"`
	Contact   string        `env:"CONTACT"`
	BaseURL   string        `env:"BASE_URL"`
	Timeout   time.Duration `env:"TIMEOUT"`
	Insecure  bool          `env:"INSECURE"` // mock servers: tests only
}

// Defaults of the specification.
func (a *Config) Defaults() {
	a.UserAgent = "MusicReporter/1.0"
	a.BaseURL = "https://musicbrainz.org/ws/2"
	a.Timeout = 30 * time.Second
}

// MusicBrainz is the provider.
type MusicBrainz struct {
	cfg    Config
	client *providers.Client
}

// New is the provider; one request a second for the whole instance.
func New(cfg Config, observer providers.HTTPObserver) *MusicBrainz {
	c := providers.NewClient("musicbrainz", 2, false, cfg.Insecure)
	c.Limiter = &providers.Limiter{PerMinute: 60, Concurrent: 1}
	c.Observer = observer
	c.Backoff = 2 * time.Second

	return &MusicBrainz{cfg: cfg, client: c}
}

// Name of the provider.
func (a *MusicBrainz) Name() string { return "musicbrainz" }

// Version of the adapter.
func (a *MusicBrainz) Version() string { return "1.0.0" }

// Enabled by MUSICBRAINZ_ENABLED.
func (a *MusicBrainz) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *MusicBrainz) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityMetadata}
}

// Info: field names come from search summaries of the docs, not a
// checked reference: unverified until confirmed on live answers.
func (a *MusicBrainz) Info() providers.Info {
	return providers.Info{
		Kind:      models.KindAPI,
		Stage:     providers.StageAnalyze,
		After:     []string{"acrcloud", "audd"},
		SendsData: true,
		Free:      true,
		Verified:  false,
		Timeout:   a.cfg.Timeout,
	}
}

// Check needs a contact for the User-Agent.
func (a *MusicBrainz) Check() error {
	if strings.TrimSpace(a.cfg.Contact) == "" {
		return models.NewError(models.CodeMissingCredentials, "MUSICBRAINZ_CONTACT is required by the MusicBrainz rate limiting rules", false, nil)
	}

	return nil
}

// userAgent is "App/1.0 ( contact )".
func (a *MusicBrainz) userAgent() string {
	return fmt.Sprintf("%s ( %s )", a.cfg.UserAgent, a.cfg.Contact)
}

// recording is a recording of an answer.
type recording struct {
	ID           string `json:"id"`
	Score        *int   `json:"score"`
	Title        string `json:"title"`
	Length       *int64 `json:"length"` // milliseconds
	ArtistCredit []struct {
		Name       string `json:"name"`
		JoinPhrase string `json:"joinphrase"`
		Artist     struct {
			ID   string `json:"id"`
			Name string `json:"name"`
		} `json:"artist"`
	} `json:"artist-credit"`
	Releases []struct {
		ID     string `json:"id"`
		Title  string `json:"title"`
		Date   string `json:"date"`
		Status string `json:"status"`
	} `json:"releases"`
	ISRCs []string `json:"isrcs"`
}

// answer is the ISRC lookup or the search.
type answer struct {
	Recordings []recording `json:"recordings"`
}

// Analyze looks up the recording.
func (a *MusicBrainz) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	isrc := strings.ToUpper(strings.TrimSpace(req.Job.ISRC))
	if isrc == "" {
		isrc = recognized(req)
	}

	var u, method string
	switch {
	case len(isrc) == 12:
		u = fmt.Sprintf("%s/isrc/%s?fmt=json&inc=artist-credits+releases+isrcs", strings.TrimRight(a.cfg.BaseURL, "/"), url.PathEscape(isrc))
		method = "isrc_lookup"
	case req.Job.Artist != "" && req.Job.Title != "" && !req.Job.Unreleased:
		q := fmt.Sprintf(`recording:"%s" AND artist:"%s"`, lucene(req.Job.Title), lucene(req.Job.Artist))
		u = fmt.Sprintf("%s/recording?query=%s&limit=5&fmt=json", strings.TrimRight(a.cfg.BaseURL, "/"), url.QueryEscape(q))
		method = "search"
	default:
		return providers.Skip(a, models.StatusSkipped, models.CodeNoInput, "no ISRC, and no released artist and title to search"), nil
	}

	call := providers.Call{
		Build: providers.JSONRequest(http.MethodGet, u, nil, map[string]string{"User-Agent": a.userAgent()}),
		Safe:  true,
		Classify: func(status int, body []byte) *models.ProviderError {
			if status == http.StatusNotFound {
				return models.NewError(models.CodeNoInput, "not found", false, nil)
			}
			if status == http.StatusServiceUnavailable {
				return models.NewError(models.CodeRateLimited, "rate limited (503)", true, nil)
			}
			return providers.Status(status, body)
		},
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Model = "ws/2"

	resp, perr := a.client.Do(ctx, call)
	if perr != nil && perr.Code == models.CodeNoInput {
		r.Warn("no recording found")
		r.Data = map[string]any{"method": method, "matched": false}
		return r, nil
	}
	if perr != nil {
		return nil, perr
	}
	r.Attempts = resp.Attempts

	var out answer
	if perr := providers.Decode(resp.Body, &out); perr != nil {
		return nil, perr
	}

	best := pick(out.Recordings, method)
	r.Data = map[string]any{"method": method, "matched": best != nil, "candidates": len(out.Recordings)}
	if best == nil {
		return r, nil
	}

	r.Ensure().Metadata = metadata(best, method)
	return r, nil
}

// recognized is the ISRC a recognition provider found.
func recognized(req *providers.Request) string {
	for _, name := range []string{"acrcloud", "audd"} {
		r := req.Results.Useful(name)
		if r == nil || r.Out == nil {
			continue
		}
		for _, rec := range r.Out.Recognition {
			if rec != nil && rec.Matched && rec.ISRC != "" {
				return strings.ToUpper(rec.ISRC)
			}
		}
	}

	return ""
}

// pick is the first recording; a search result needs a score of 90.
func pick(list []recording, method string) *recording {
	for i := range list {
		r := &list[i]
		if method == "search" && (r.Score == nil || *r.Score < 90) {
			continue
		}

		return r
	}

	return nil
}

// metadata of a recording: only identifiers MusicBrainz returned.
func metadata(r *recording, method string) map[string]any {
	var artists []map[string]any
	credit := ""
	for _, c := range r.ArtistCredit {
		artists = append(artists, map[string]any{"name": c.Artist.Name, "musicbrainz_id": c.Artist.ID})
		credit += c.Name + c.JoinPhrase
	}

	var releases []map[string]any
	for i, rel := range r.Releases {
		if i == 10 {
			break
		}
		releases = append(releases, map[string]any{"musicbrainz_id": rel.ID, "title": rel.Title, "date": rel.Date, "status": rel.Status})
	}

	md := map[string]any{
		"recording_id": r.ID,
		"title":        r.Title,
		"artist":       credit,
		"artists":      artists,
		"releases":     releases,
		"isrcs":        r.ISRCs,
		"method":       method,
	}

	if r.Length != nil {
		md["length_seconds"] = float64(*r.Length) / 1000
	}
	if r.Score != nil {
		md["search_score"] = *r.Score
	}

	return md
}

// lucene escapes the special characters of a query term.
func lucene(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, `+`, `\+`, `-`, `\-`, `!`, `\!`, `(`, `\(`, `)`, `\)`, `{`, `\{`, `}`, `\}`, `[`, `\[`, `]`, `\]`, `^`, `\^`, `~`, `\~`, `*`, `\*`, `?`, `\?`, `:`, `\:`, `/`, `\/`)
	return r.Replace(s)
}

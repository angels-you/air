// Package lastfm reads similar artists, similar tracks and tags from the
// Last.fm api by artist and title (metadata only, never audio). Last.fm
// data is for non-commercial use unless a written agreement exists: the
// providers policy must record it before production use.
package lastfm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// Config are the LASTFM_* keys.
type Config struct {
	Enabled  bool          `env:"ENABLED"`
	APIKey   string        `env:"API_KEY"`
	BaseURL  string        `env:"BASE_URL"`
	Limit    int           `env:"LIMIT"`
	Timeout  time.Duration `env:"TIMEOUT"`
	Insecure bool          `env:"INSECURE"`
}

// Defaults of the provider.
func (a *Config) Defaults() {
	a.BaseURL = "https://ws.audioscrobbler.com/2.0/"
	a.Limit = 20
	a.Timeout = 30 * time.Second
}

// LastFM is the provider.
type LastFM struct {
	cfg    Config
	client *providers.Client
}

// New is the provider.
func New(cfg Config, observer providers.HTTPObserver) *LastFM {
	c := providers.NewClient("lastfm", 3, false, cfg.Insecure)
	c.Limiter = &providers.Limiter{PerMinute: 240, Concurrent: 4}
	c.Observer = observer

	return &LastFM{cfg: cfg, client: c}
}

// Name of the provider.
func (a *LastFM) Name() string { return "lastfm" }

// Version of the adapter.
func (a *LastFM) Version() string { return "1.0.0" }

// Enabled by LASTFM_ENABLED.
func (a *LastFM) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *LastFM) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilitySimilarArtists, models.CapabilitySimilarTracks, models.CapabilityGenre}
}

// Info: JSON field names are from search summaries: unverified.
func (a *LastFM) Info() providers.Info {
	return providers.Info{
		Kind:      models.KindAPI,
		Stage:     providers.StageAnalyze,
		SendsData: true,
		Free:      true,
		Verified:  false,
		Timeout:   a.cfg.Timeout,
	}
}

// Check needs the key.
func (a *LastFM) Check() error {
	if strings.TrimSpace(a.cfg.APIKey) == "" {
		return models.NewError(models.CodeMissingCredentials, "LASTFM_API_KEY is not set", false, nil)
	}

	return nil
}

// apiError is an error answer, sometimes with http 200.
type apiError struct {
	Error   int    `json:"error"`
	Message string `json:"message"`
}

// get calls one method; nil body for "not found" (error 6).
func (a *LastFM) get(ctx context.Context, params url.Values) ([]byte, int, *models.ProviderError) {
	params.Set("api_key", a.cfg.APIKey)
	params.Set("format", "json")
	params.Set("autocorrect", "1")

	call := providers.Call{
		Build: providers.JSONRequest(http.MethodGet, a.cfg.BaseURL+"?"+params.Encode(), nil, nil),
		Safe:  true,
		Classify: func(status int, body []byte) *models.ProviderError {
			return a.apiError(body, providers.Status(status, body))
		},
	}

	resp, perr := a.client.Do(ctx, call)
	if perr != nil {
		if perr.Code == models.CodeNoInput {
			return nil, 0, nil
		}
		return nil, 0, perr
	}

	if e := a.apiError(resp.Body, nil); e != nil {
		if e.Code == models.CodeNoInput {
			return nil, resp.Attempts, nil
		}
		return nil, resp.Attempts, e
	}

	return resp.Body, resp.Attempts, nil
}

// apiError maps a Last.fm error body; fallback when there is none.
func (a *LastFM) apiError(body []byte, fallback *models.ProviderError) *models.ProviderError {
	var e apiError
	if json.Unmarshal(body, &e) != nil || e.Error == 0 {
		return fallback
	}

	msg := "last.fm error " + strconv.Itoa(e.Error) + ": " + providers.Cut(e.Message, 200)
	switch e.Error {
	case 6:
		return models.NewError(models.CodeNoInput, msg, false, nil)
	case 10, 26:
		return models.NewError(models.CodeInvalidCredentials, msg, false, nil)
	case 16:
		return models.NewError(models.CodeProviderUnavailable, msg, true, nil)
	case 29:
		return models.NewError(models.CodeRateLimited, msg, true, nil)
	}

	return models.NewError(models.CodeProviderError, msg, false, nil)
}

// flex is a number that may come as a string.
type flex float64

// UnmarshalJSON reads a number or a numeric string.
func (a *flex) UnmarshalJSON(b []byte) error {
	s := strings.Trim(string(b), `"`)
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		*a = 0
		return nil
	}

	*a = flex(f)
	return nil
}

// Analyze reads similar artists, similar tracks and top tags.
func (a *LastFM) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	artist, title := strings.TrimSpace(req.Job.Artist), strings.TrimSpace(req.Job.Title)
	if artist == "" {
		return providers.Skip(a, models.StatusSkipped, models.CodeNoInput, "no artist name"), nil
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Model = "2.0"
	out := r.Ensure()
	limit := strconv.Itoa(max(a.cfg.Limit, 1))
	scoreType := "lastfm_match"

	// similar artists
	if req.Options.SimilarArtists {
		body, n, perr := a.get(ctx, url.Values{"method": {"artist.getsimilar"}, "artist": {artist}, "limit": {limit}})
		r.Attempts += n
		if perr != nil {
			return nil, perr
		}

		var x struct {
			Similar struct {
				Artist []struct {
					Name  string `json:"name"`
					MBID  string `json:"mbid"`
					Match flex   `json:"match"`
				} `json:"artist"`
			} `json:"similarartists"`
		}
		if body != nil && json.Unmarshal(body, &x) == nil {
			for _, s := range x.Similar.Artist {
				score := float64(s.Match)
				ids := map[string]string{}
				if s.MBID != "" {
					ids["musicbrainz"] = s.MBID
				}
				out.SimilarArtists = append(out.SimilarArtists, models.SimilarArtist{
					Name: s.Name, Score: &score, ScoreType: &scoreType,
					Method: models.MethodCatalogRecommendation, Provider: "lastfm", IDs: ids,
				})
			}
		}
	}

	// similar tracks and tags need a title of a released track
	if title != "" && req.Job.Released() {
		if req.Options.SimilarTracks {
			body, n, perr := a.get(ctx, url.Values{"method": {"track.getsimilar"}, "artist": {artist}, "track": {title}, "limit": {limit}})
			r.Attempts += n
			if perr != nil {
				return nil, perr
			}

			var x struct {
				Similar struct {
					Track []struct {
						Name   string `json:"name"`
						MBID   string `json:"mbid"`
						Match  flex   `json:"match"`
						Artist struct {
							Name string `json:"name"`
						} `json:"artist"`
					} `json:"track"`
				} `json:"similartracks"`
			}
			if body != nil && json.Unmarshal(body, &x) == nil {
				for _, s := range x.Similar.Track {
					score := float64(s.Match)
					ids := map[string]string{}
					if s.MBID != "" {
						ids["musicbrainz"] = s.MBID
					}
					out.SimilarTracks = append(out.SimilarTracks, models.SimilarTrack{
						Artist: s.Artist.Name, Title: s.Name, Score: &score, ScoreType: &scoreType,
						Method: models.MethodCatalogRecommendation, Provider: "lastfm", Verified: true,
						IDs: ids, Links: map[string]string{},
					})
				}
			}
		}

		body, n, perr := a.get(ctx, url.Values{"method": {"track.gettoptags"}, "artist": {artist}, "track": {title}})
		r.Attempts += n
		if perr == nil && body != nil {
			var x struct {
				TopTags struct {
					Tag []struct {
						Name  string `json:"name"`
						Count flex   `json:"count"`
					} `json:"tag"`
				} `json:"toptags"`
			}
			if json.Unmarshal(body, &x) == nil {
				tags := &models.Tags{}
				for i, t := range x.TopTags.Tag {
					if i == 15 {
						break
					}
					c := float64(t.Count)
					tags.Other = append(tags.Other, models.Tag{Label: strings.ToLower(t.Name), Score: &c, ScoreType: "lastfm_tag_count"})
				}
				if !tags.Empty() {
					out.Tags = tags
				}
			}
		}
	}

	r.Data = map[string]any{"similar_artists": len(out.SimilarArtists), "similar_tracks": len(out.SimilarTracks)}
	return r, nil
}

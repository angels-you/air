// SPDX-License-Identifier: MIT

// Package client talks to the essentia service (services/essentia).
package client

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

// Client of one essentia service.
type Client struct {
	base             *url.URL
	token            string
	HTTP             *http.Client
	MaxResponseBytes int64
}

// Warning is a stage of the analysis that failed or was skipped.
type Warning struct {
	Stage   string `json:"stage"`
	Message string `json:"message"`
}

// Technical describes the analyzed copy (mono 44.1 kHz), not the master.
type Technical struct {
	AnalysisSampleRateHz int     `json:"analysis_sample_rate_hz"`
	AnalysisChannels     int     `json:"analysis_channels"`
	DurationSeconds      float64 `json:"duration_seconds"`
	SourceSizeBytes      int64   `json:"source_size_bytes"`
	SourceSHA256         string  `json:"source_sha256"`
}

// Stats of a frame-level descriptor.
type Stats struct {
	Mean *float64 `json:"mean"`
	Std  *float64 `json:"std"`
	Min  *float64 `json:"min"`
	Max  *float64 `json:"max"`
}

// BPMHistogram are the two strongest tempi of the beat intervals.
type BPMHistogram struct {
	FirstPeakBPM     *float64 `json:"first_peak_bpm"`
	FirstPeakWeight  *float64 `json:"first_peak_weight"`
	FirstPeakSpread  *float64 `json:"first_peak_spread"`
	SecondPeakBPM    *float64 `json:"second_peak_bpm"`
	SecondPeakWeight *float64 `json:"second_peak_weight"`
	SecondPeakSpread *float64 `json:"second_peak_spread"`
}

// Rhythm of RhythmExtractor2013 (multifeature).
type Rhythm struct {
	BPM               *float64      `json:"bpm"`
	Confidence        *float64      `json:"confidence"`      // 0..5.32, native scale
	ConfidenceUnit    *float64      `json:"confidence_unit"` // the same scaled to 0..1
	Method            string        `json:"method"`
	BeatCount         int           `json:"beat_count"`
	BeatsSeconds      []float64     `json:"beats_seconds"`
	IntervalSeconds   *Stats        `json:"interval_seconds"`
	TempoVariationBPM *float64      `json:"tempo_variation_bpm"`
	BPMHistogram      *BPMHistogram `json:"bpm_histogram"`
	OnsetRate         *float64      `json:"onset_rate"` // onsets per second
}

// KeyReading is the key by one profile of KeyExtractor.
type KeyReading struct {
	Profile  string   `json:"profile"`
	Key      string   `json:"key"`
	Scale    string   `json:"scale"`
	Strength *float64 `json:"strength"`
	Camelot  *string  `json:"camelot"`
}

// HPCP is the mean harmonic pitch class profile.
type HPCP struct {
	Bins   []string  `json:"bins"`
	Values []float64 `json:"values"`
}

// Tonal is the strongest key reading and the tonal descriptors.
type Tonal struct {
	Key           string       `json:"key"`
	Scale         string       `json:"scale"`
	Strength      *float64     `json:"strength"` // native scale, not a probability
	Camelot       *string      `json:"camelot"`
	Profile       string       `json:"profile"`
	ProfilesAgree int          `json:"profiles_agree"`
	Profiles      []KeyReading `json:"profiles"`
	HPCPMean      *HPCP        `json:"hpcp_mean"`
}

// Danceability by detrended fluctuation analysis, 0..~3.
type Danceability struct {
	Value  *float64 `json:"value"`
	Method string   `json:"method"`
	Range  string   `json:"range"`
}

// ChordShare is a chord and the share of frames it sounds in.
type ChordShare struct {
	Chord string  `json:"chord"`
	Share float64 `json:"share"`
}

// Chords of ChordsDetection on the HPCP frames.
type Chords struct {
	Top         []ChordShare `json:"top"`
	Distinct    int          `json:"distinct"`
	ChangesRate *float64     `json:"changes_rate"`
	NumberRate  *float64     `json:"number_rate"`
	Key         string       `json:"key"`
	Scale       string       `json:"scale"`
}

// Music are the musical estimates of the signal processing part.
type Music struct {
	Rhythm       *Rhythm       `json:"rhythm"`
	Tonal        *Tonal        `json:"tonal"`
	Danceability *Danceability `json:"danceability"`
	Chords       *Chords       `json:"chords"`
}

// Signal levels of the mono copy.
type Signal struct {
	MonoRMSdBFS  *float64 `json:"mono_rms_dbfs"`
	MonoPeakdBFS *float64 `json:"mono_peak_dbfs"`
}

// Dynamics of DynamicComplexity.
type Dynamics struct {
	DynamicComplexityDB *float64 `json:"dynamic_complexity_db"`
	LoudnessDBEstimate  *float64 `json:"loudness_db_estimate"`
}

// Spectral statistics over the non silent frames.
type Spectral struct {
	CentroidHz *Stats `json:"centroid_hz"`
	RolloffHz  *Stats `json:"rolloff_hz"`
	Flatness   *Stats `json:"flatness"`
	Complexity *Stats `json:"complexity"`
	ZCR        *Stats `json:"zcr"`
	Dissonance *Stats `json:"dissonance"`
	MFCC       *struct {
		Mean []float64 `json:"mean"`
		Std  []float64 `json:"std"`
	} `json:"mfcc"`
	FrameSize int `json:"frame_size"`
	HopSize   int `json:"hop_size"`
	Frames    int `json:"frames"`
}

// Descriptors are the low level descriptors.
type Descriptors struct {
	Signal   *Signal   `json:"signal"`
	Dynamics *Dynamics `json:"dynamics"`
	Spectral *Spectral `json:"spectral"`
}

// Tag is a label with the mean activation of the model, not a probability.
type Tag struct {
	Label  string  `json:"label"`
	Parent string  `json:"parent,omitempty"` // Discogs genre of a style
	Score  float64 `json:"score"`
}

// Classifier is a two class head: the score of its positive class.
type Classifier struct {
	Model   string             `json:"model"`
	Label   string             `json:"label"`
	Score   float64            `json:"score"`
	Classes map[string]float64 `json:"classes"`
	Shares  map[string]float64 `json:"shares"` // share of the patches where the class wins
}

// Regression is a head with continuous outputs in the scale of its dataset.
type Regression struct {
	Model  string             `json:"model"`
	Values map[string]float64 `json:"values"`
	Std    map[string]float64 `json:"std"`
}

// Category is a head that picks one of several classes.
type Category struct {
	Model   string `json:"model"`
	Classes []Tag  `json:"classes"`
}

// Extractor is an embedding model that ran.
type Extractor struct {
	Name       string `json:"name"`
	Algorithm  string `json:"algorithm"`
	Version    string `json:"version"` // first 12 hex of the sha256 of the weights
	Patches    int    `json:"patches"`
	Dimensions int    `json:"dimensions"`
}

// Models are the outputs of the MTG models, nil without weights.
type Models struct {
	ScoreType     string                `json:"score_type"`
	Extractors    []Extractor           `json:"extractors"`
	Genres        []Tag                 `json:"genres"`
	Subgenres     []Tag                 `json:"subgenres"`
	Moods         []Tag                 `json:"moods"`
	Instruments   []Tag                 `json:"instruments"`
	Vocals        []Tag                 `json:"vocals"`
	Tags          []Tag                 `json:"tags"`
	JamendoGenres []Tag                 `json:"jamendo_genres"`
	Other         map[string][]Tag      `json:"other"`
	Classifiers   map[string]Classifier `json:"classifiers"`
	Regressions   map[string]Regression `json:"regressions"`
	Categories    map[string]Category   `json:"categories"`
}

// Embedding is the mean pooled, L2 normalized embedding of one extractor.
type Embedding struct {
	Type        string    `json:"type"`
	Model       string    `json:"model"`
	Version     string    `json:"version"`
	Dimensions  int       `json:"dimensions"`
	Normalized  bool      `json:"normalized"`
	Aggregation string    `json:"aggregation"`
	Segments    int       `json:"segments"`
	Vector      []float32 `json:"vector"`
}

// Result is the answer of /v1/analyze.
type Result struct {
	SchemaVersion int              `json:"schema_version"`
	Provider      string           `json:"provider"`
	Version       string           `json:"version"`
	Status        string           `json:"status"` // complete or partial
	Technical     Technical        `json:"technical"`
	Music         Music            `json:"music"`
	Descriptors   Descriptors      `json:"descriptors"`
	Models        *Models          `json:"models"`
	Embeddings    []Embedding      `json:"embeddings"`
	Warnings      []Warning        `json:"warnings"`
	TimingsMS     map[string]int64 `json:"timings_ms"`
	ElapsedMS     int64            `json:"elapsed_ms"`
}

// Loaded says which models the service holds in memory.
type Loaded struct {
	Extractors []struct {
		Name      string `json:"name"`
		Algorithm string `json:"algorithm"`
		SHA256    string `json:"sha256"`
	} `json:"extractors"`
	Heads []struct {
		Name    string `json:"name"`
		File    string `json:"file"`
		On      string `json:"on"`
		Classes int    `json:"classes"`
	} `json:"heads"`
	Warnings []string `json:"warnings"`
}

// Ready is the answer of /ready.
type Ready struct {
	Status   string `json:"status"`
	Provider string `json:"provider"`
	Version  string `json:"version"`
	Models   Loaded `json:"models"`
}

// APIError is an error answer of the service.
type APIError struct {
	Status     int
	Code       string
	Message    string
	RetryAfter string
}

// Error implements error.
func (e *APIError) Error() string {
	return fmt.Sprintf("essentia HTTP %d (%s): %s", e.Status, e.Code, e.Message)
}

// New makes a client; token is the optional bearer token of the service.
func New(baseURL, token string) (*Client, error) {
	u, err := url.Parse(baseURL)
	if err != nil || u == nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return nil, fmt.Errorf("invalid Essentia base URL")
	}

	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil // Do not send unreleased audio through environment proxies.
	h := &http.Client{Transport: transport, Timeout: 15 * time.Minute, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}

	return &Client{base: u, token: token, HTTP: h, MaxResponseBytes: 8 << 20}, nil
}

// request sends one call and decodes the json answer into out.
func (c *Client) request(ctx context.Context, method, path string, body io.Reader, size int64, out any) error {
	u := *c.base
	u.Path = strings.TrimRight(u.Path, "/") + path
	u.RawPath = ""

	req, err := http.NewRequestWithContext(ctx, method, u.String(), body)
	if err != nil {
		return err
	}

	req.Header.Set("Accept", "application/json")
	if body != nil {
		req.Header.Set("Content-Type", "application/octet-stream")
		req.ContentLength = size
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}

	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	max := c.MaxResponseBytes
	if max <= 0 {
		max = 8 << 20
	}

	data, err := io.ReadAll(io.LimitReader(resp.Body, max+1))
	if err != nil {
		return err
	}
	if int64(len(data)) > max {
		return fmt.Errorf("essentia response exceeds %d bytes", max)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		var payload struct {
			Error struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		_ = json.Unmarshal(data, &payload)
		if payload.Error.Message == "" {
			payload.Error.Message = http.StatusText(resp.StatusCode)
		}

		return &APIError{resp.StatusCode, payload.Error.Code, payload.Error.Message, resp.Header.Get("Retry-After")}
	}

	err = json.Unmarshal(data, out)
	if err != nil {
		return fmt.Errorf("decode Essentia response: %w", err)
	}

	return nil
}

// Health is the liveness of the service.
func (c *Client) Health(ctx context.Context) (map[string]any, error) {
	var v map[string]any
	err := c.request(ctx, http.MethodGet, "/health", nil, 0, &v)
	return v, err
}

// Ready succeeds when essentia is imported and the models are loaded;
// otherwise the error is an *APIError with status 503.
func (c *Client) Ready(ctx context.Context) (*Ready, error) {
	var v Ready
	err := c.request(ctx, http.MethodGet, "/ready", nil, 0, &v)
	if err != nil {
		return nil, err
	}

	return &v, nil
}

// Capabilities are the limits and the loaded models.
func (c *Client) Capabilities(ctx context.Context) (map[string]any, error) {
	var v map[string]any
	err := c.request(ctx, http.MethodGet, "/v1/capabilities", nil, 0, &v)
	return v, err
}

// Analyze uploads the audio bytes of r; size -1 is unknown.
func (c *Client) Analyze(ctx context.Context, r io.Reader, size int64) (*Result, error) {
	if r == nil || size == 0 || size < -1 {
		return nil, fmt.Errorf("audio reader and positive size (or -1) required")
	}

	var v Result
	err := c.request(ctx, http.MethodPost, "/v1/analyze", r, size, &v)
	if err != nil {
		return nil, err
	}

	if v.SchemaVersion != 2 || v.Provider != "essentia" || (v.Status != "complete" && v.Status != "partial") {
		return nil, fmt.Errorf("unexpected Essentia response schema or status")
	}

	return &v, nil
}

// AnalyzeFile uploads a local audio file.
func (c *Client) AnalyzeFile(ctx context.Context, path string) (*Result, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	s, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !s.Mode().IsRegular() {
		return nil, fmt.Errorf("not a regular file")
	}

	return c.Analyze(ctx, f, s.Size())
}

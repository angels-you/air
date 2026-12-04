// Package musicnn is the HTTP client of the musicnn service
// (services/musicnn): music tags and the penultimate layer embedding of
// the MSD_musicnn and MTT_musicnn models.
package musicnn

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
)

// DefaultURL of the service.
const DefaultURL = "http://127.0.0.1:8090"

// Models of the service.
const (
	ModelMSD = "MSD_musicnn" // Million Song Dataset, 50 last.fm tags
	ModelMTT = "MTT_musicnn" // MagnaTagATune, 50 tags
)

// ScoreSigmoid is the score of a tag: the sigmoid output of the tagger
// for that tag averaged over the windows. Not a calibrated probability.
const ScoreSigmoid = "sigmoid_tag_activation"

// ErrAnswer is an answer of the service that is not usable.
var ErrAnswer = errors.New("musicnn: bad answer")

// maxResponse bounds the answer of the service: two taggrams of an hour fit.
const maxResponse = 32 << 20

// Client of the service.
type Client struct {
	BaseURL string
	Token   string // bearer token, empty: none
	HTTP    *http.Client
}

// New is a client of the service at base. The http client carries no
// timeout: the deadline is the context of every call.
func New(base string) *Client {
	if base == "" {
		base = DefaultURL
	}

	return &Client{BaseURL: strings.TrimRight(base, "/"), HTTP: &http.Client{}}
}

// Options of Analyze.
type Options struct {
	Models       []string // empty: every model the service loaded
	NoEmbeddings bool     // leave the vectors out
	Taggram      bool     // the scores of every window too
}

// Tag is one tag of a model with its score over the windows of the track.
type Tag struct {
	Tag  string   `json:"tag"`
	Mean *float64 `json:"mean"`
	Max  *float64 `json:"max"`
	Min  *float64 `json:"min"`
	Std  *float64 `json:"std"`
}

// ModelResult is the answer of one model.
type ModelResult struct {
	Model     string `json:"model"`
	Dataset   string `json:"dataset"`
	ScoreType string `json:"score_type"`
	Tags      []Tag  `json:"tags"` // in the order of the model vocabulary

	Embedding            []float32 `json:"embedding,omitempty"` // unit vector
	EmbeddingDim         int       `json:"embedding_dim,omitempty"`
	EmbeddingLayer       string    `json:"embedding_layer,omitempty"`
	EmbeddingAggregation string    `json:"embedding_aggregation,omitempty"`
	EmbeddingNormalized  bool      `json:"embedding_normalized,omitempty"`
	EmbeddingNorm        *float64  `json:"embedding_norm,omitempty"` // length before normalization

	Taggram [][]float32 `json:"taggram,omitempty"` // windows x tags
}

// Result is the answer of the service.
type Result struct {
	Library             string        `json:"library"`
	Version             string        `json:"version"`  // of the musicnn package
	Revision            string        `json:"revision"` // of the image, may be empty
	DurationSeconds     float64       `json:"duration_seconds"`
	AnalyzedSeconds     float64       `json:"analyzed_seconds"` // whole windows only
	SampleRate          int           `json:"sample_rate"`
	WindowSeconds       float64       `json:"window_seconds"`
	Windows             int           `json:"windows"`
	WindowStartsSeconds []float64     `json:"window_starts_seconds,omitempty"`
	Models              []ModelResult `json:"models"`
	ElapsedMS           int64         `json:"elapsed_ms"`
}

// Health is the answer of /healthz.
type Health struct {
	Status   string   `json:"status"`
	Ready    bool     `json:"ready"`
	Models   []string `json:"models"`
	Library  string   `json:"library"`
	Version  string   `json:"version"`
	Revision string   `json:"revision"`
}

// ModelInfo is one loaded model.
type ModelInfo struct {
	Name         string   `json:"name"`
	Dataset      string   `json:"dataset"`
	Labels       []string `json:"labels"`
	EmbeddingDim int      `json:"embedding_dim"`
}

// Error is an error answer of the service.
type Error struct {
	Status  int
	Code    string // busy, too_short, invalid_audio, too_large, bad_request, unauthorized, internal
	Message string
}

// Error is the text of the error.
func (a *Error) Error() string {
	return fmt.Sprintf("musicnn: http %d %s: %s", a.Status, a.Code, a.Message)
}

// Retryable says the same request may pass later.
func (a *Error) Retryable() bool {
	return a.Status == http.StatusTooManyRequests || a.Status >= 500
}

// do sends one request and decodes the JSON answer into dst.
func (a *Client) do(ctx context.Context, method, path string, body io.Reader, size int64, dst any) error {
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(a.BaseURL, "/")+path, body)
	if err != nil {
		return err
	}

	if body != nil {
		req.Header.Set("Content-Type", "application/octet-stream")
		if size >= 0 {
			req.ContentLength = size
		}
	}
	req.Header.Set("Accept", "application/json")
	if a.Token != "" {
		req.Header.Set("Authorization", "Bearer "+a.Token)
	}

	hc := a.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}

	resp, err := hc.Do(req)
	if err != nil {
		return fmt.Errorf("musicnn request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 65536))

		var payload struct {
			Error string `json:"error"`
			Code  string `json:"code"`
		}
		_ = json.Unmarshal(b, &payload)
		if payload.Error == "" {
			payload.Error = strings.TrimSpace(string(b))
		}
		if payload.Error == "" {
			payload.Error = resp.Status
		}

		return &Error{Status: resp.StatusCode, Code: payload.Code, Message: payload.Error}
	}

	reader := &io.LimitedReader{R: resp.Body, N: maxResponse + 1}
	err = json.NewDecoder(reader).Decode(dst)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrAnswer, err)
	}
	if reader.N <= 0 {
		return fmt.Errorf("%w: too large", ErrAnswer)
	}

	return nil
}

// Health asks the readiness route: it answers only with the models loaded.
func (a *Client) Health(ctx context.Context) (*Health, error) {
	var out Health
	err := a.do(ctx, http.MethodGet, "/healthz", nil, 0, &out)
	if err != nil {
		return nil, err
	}

	if out.Status != "ok" || !out.Ready || len(out.Models) == 0 {
		return nil, &Error{Status: http.StatusServiceUnavailable, Code: "not_ready", Message: "models are not loaded"}
	}

	return &out, nil
}

// Models lists the loaded models and their tag vocabularies.
func (a *Client) Models(ctx context.Context) ([]ModelInfo, error) {
	var out struct {
		Models []ModelInfo `json:"models"`
	}
	err := a.do(ctx, http.MethodGet, "/v1/models", nil, 0, &out)

	return out.Models, err
}

// Analyze streams the audio bytes of r; size -1 is an unknown length. No
// retry is made: the reader may not rewind.
func (a *Client) Analyze(ctx context.Context, r io.Reader, size int64, opts Options) (*Result, error) {
	if r == nil || size == 0 || size < -1 {
		return nil, errors.New("musicnn: no audio")
	}

	q := url.Values{}
	if len(opts.Models) > 0 {
		q.Set("models", strings.Join(opts.Models, ","))
	}
	q.Set("embeddings", strconv.FormatBool(!opts.NoEmbeddings))
	q.Set("taggram", strconv.FormatBool(opts.Taggram))

	var out Result
	err := a.do(ctx, http.MethodPost, "/v1/analyze?"+q.Encode(), r, size, &out)
	if err != nil {
		return nil, err
	}

	if len(out.Models) == 0 || out.Windows <= 0 {
		return nil, fmt.Errorf("%w: no model result", ErrAnswer)
	}

	return &out, nil
}

// AnalyzeFile uploads a file.
func (a *Client) AnalyzeFile(ctx context.Context, filename string, opts Options) (*Result, error) {
	f, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	stat, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !stat.Mode().IsRegular() {
		return nil, errors.New("musicnn: not a regular file")
	}

	return a.Analyze(ctx, f, stat.Size(), opts)
}

// Valid checks an embedding: the announced length, finite values and
// not all zeros.
func Valid(v []float32, dimensions int) error {
	if len(v) == 0 || len(v) != dimensions {
		return fmt.Errorf("musicnn: embedding has %d values, want %d", len(v), dimensions)
	}

	var sum float64
	for _, x := range v {
		f := float64(x)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return errors.New("musicnn: embedding has a non-finite value")
		}
		sum += f * f
	}

	if sum == 0 {
		return errors.New("musicnn: embedding is all zeros")
	}

	return nil
}

// Unit reports a vector of length one.
func Unit(v []float32) bool {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}

	return math.Abs(math.Sqrt(sum)-1) < 1e-3
}

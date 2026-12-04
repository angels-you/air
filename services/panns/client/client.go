// Package panns is a standard-library-only client for the PANNs HTTP service.
package panns

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// Tag is one AudioSet class: Score is the mean of the sigmoid output over
// the windows (weighted by window length), Max its maximum over the windows.
// The scores are independent per class and not calibrated probabilities.
type Tag struct {
	Index int     `json:"index"`
	ID    string  `json:"id"`
	Label string  `json:"label"`
	Score float64 `json:"score"`
	Max   float64 `json:"max"`
}

// Segment is one window with its top tags (Options.Segments).
type Segment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Tags  []Tag   `json:"tags"`
}

// Classes are all 527 AudioSet classes in index order, as columns.
type Classes struct {
	IDs    []string  `json:"ids"`
	Labels []string  `json:"labels"`
	Mean   []float64 `json:"mean"`
	Max    []float64 `json:"max"`
}

// Timeline is the score of a few classes (Speech, Singing, Music) in
// every window: Scores[label][i] belongs to Starts[i]..Ends[i] seconds.
type Timeline struct {
	Starts []float64            `json:"starts"`
	Ends   []float64            `json:"ends"`
	Scores map[string][]float64 `json:"scores"`
}

// Result is the answer of /v1/analyze.
type Result struct {
	Model         string            `json:"model"`
	Version       string            `json:"version"` // first 12 hex of the checkpoint sha256
	Packages      map[string]string `json:"packages"`
	Device        string            `json:"device"`
	SampleRate    int               `json:"sample_rate"`
	Duration      float64           `json:"duration"`
	WindowSeconds int               `json:"window_seconds"`
	WindowCount   int               `json:"window_count"`
	Aggregation   string            `json:"aggregation"`
	ScoreType     string            `json:"score_type"`
	Tags          []Tag             `json:"tags"`
	Classes       Classes           `json:"classes"`
	Timeline      Timeline          `json:"timeline"`
	EmbeddingDim  int               `json:"embedding_dim"`
	Embedding     []float32         `json:"embedding,omitempty"` // mean over windows, not normalized
	Segments      []Segment         `json:"segments,omitempty"`
}

// ModelInfo is the answer of /v1/model.
type ModelInfo struct {
	Model           string            `json:"model"`
	Version         string            `json:"version"`
	Packages        map[string]string `json:"packages"`
	Device          string            `json:"device"`
	SampleRate      int               `json:"sample_rate"`
	Classes         int               `json:"classes"`
	EmbeddingDim    int               `json:"embedding_dim"`
	MaxUploadBytes  int64             `json:"max_upload_bytes"`
	MaxAudioSeconds int               `json:"max_audio_seconds"`
	WindowSeconds   int               `json:"window_seconds"`
}

// Options of Analyze. TopK 0 is 20, SegmentTopK 0 is 5.
type Options struct {
	TopK        int
	NoEmbedding bool
	Segments    bool
	SegmentTopK int
}

// Client of one panns service.
type Client struct {
	BaseURL string
	APIKey  string
	HTTP    *http.Client
}

// HTTPError is a non 2xx answer; Detail is the "detail" text of the
// service when the body is its JSON error, else the raw body.
type HTTPError struct {
	StatusCode int
	Body       string
	Detail     string
}

// Error of the answer.
func (e *HTTPError) Error() string { return fmt.Sprintf("panns: HTTP %d: %s", e.StatusCode, e.Detail) }

// New is a client of the service at baseURL.
func New(baseURL string) *Client {
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), HTTP: &http.Client{Timeout: 15 * time.Minute}}
}

// do sends one request and decodes the JSON answer into out.
func (c *Client) do(ctx context.Context, method, path string, body io.Reader, size int64, out any) error {
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.BaseURL, "/")+path, body)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/octet-stream")
		if size >= 0 {
			req.ContentLength = size
		}
	}
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	hc := c.HTTP
	if hc == nil {
		hc = &http.Client{Timeout: 15 * time.Minute}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		e := &HTTPError{StatusCode: resp.StatusCode, Body: string(b), Detail: strings.TrimSpace(string(b))}
		var body struct {
			Detail any `json:"detail"`
		}
		if json.Unmarshal(b, &body) == nil && body.Detail != nil {
			if text, ok := body.Detail.(string); ok {
				e.Detail = text
			} else if raw, err := json.Marshal(body.Detail); err == nil {
				e.Detail = string(raw)
			}
		}
		return e
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 64<<20)).Decode(out)
}

// Analyze streams a raw audio reader. Use size=-1 for unknown length.
func (c *Client) Analyze(ctx context.Context, r io.Reader, size int64, o Options) (*Result, error) {
	if r == nil || size == 0 || size < -1 {
		return nil, fmt.Errorf("panns: invalid audio reader or size")
	}
	if o.TopK == 0 {
		o.TopK = 20
	}
	if o.TopK < 1 || o.TopK > 527 {
		return nil, fmt.Errorf("panns: top_k must be 1..527")
	}
	if o.SegmentTopK == 0 {
		o.SegmentTopK = 5
	}
	if o.SegmentTopK < 1 || o.SegmentTopK > 527 {
		return nil, fmt.Errorf("panns: segment_top_k must be 1..527")
	}
	q := url.Values{"top_k": {strconv.Itoa(o.TopK)}, "embedding": {strconv.FormatBool(!o.NoEmbedding)}, "segments": {strconv.FormatBool(o.Segments)}, "segment_top_k": {strconv.Itoa(o.SegmentTopK)}}
	var result Result
	if err := c.do(ctx, http.MethodPost, "/v1/analyze?"+q.Encode(), r, size, &result); err != nil {
		return nil, err
	}
	return &result, nil
}

// AnalyzeFile uploads a local audio file.
func (c *Client) AnalyzeFile(ctx context.Context, path string, o Options) (*Result, error) {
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
		return nil, fmt.Errorf("panns: not a regular file")
	}
	return c.Analyze(ctx, f, s.Size(), o)
}

// Ready reports the model loaded.
func (c *Client) Ready(ctx context.Context) error {
	var out struct {
		Status string `json:"status"`
	}
	if err := c.do(ctx, http.MethodGet, "/readyz", nil, 0, &out); err != nil {
		return err
	}
	if out.Status != "ready" {
		return fmt.Errorf("panns: not ready")
	}
	return nil
}

// Model is the loaded model and the limits of the service.
func (c *Client) Model(ctx context.Context) (*ModelInfo, error) {
	var out ModelInfo
	if err := c.do(ctx, http.MethodGet, "/v1/model", nil, 0, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

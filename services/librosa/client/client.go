// Package client is the Go HTTP client of the librosa service.
package client

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// Client talks to one librosa service.
type Client struct {
	BaseURL string
	APIKey  string // optional bearer token (LIBROSA_API_KEY of the service)
	HTTP    *http.Client
}

// Result is the answer of POST /v1/analyze. Unknown values of Features
// are null. Features are aggregated over the track; Data holds the beat
// times (seconds) and coarse curves.
type Result struct {
	Engine       string         `json:"engine"`
	Version      string         `json:"version"`
	ElapsedMS    int64          `json:"elapsed_ms"`
	AudioSeconds *float64       `json:"audio_seconds"`
	SampleRate   int            `json:"sample_rate"`
	Features     map[string]any `json:"features"`
	Data         map[string]any `json:"data"`
	Warnings     []string       `json:"warnings"`
}

// Health is the answer of /health and /ready.
type Health struct {
	Status  string `json:"status"`
	Engine  string `json:"engine"`
	Version string `json:"version"`
}

// APIError is an error answer of the service.
type APIError struct {
	StatusCode int
	Code       string // invalid_audio, too_short, timeout, busy, not_ready, model_unavailable, unauthorized, bad_request, internal
	Message    string
	RetryAfter string
}

// Error is the text of the error.
func (e *APIError) Error() string {
	return fmt.Sprintf("librosa http %d: %s: %s", e.StatusCode, e.Code, e.Message)
}

// New is a client of the service at baseURL.
func New(baseURL string) *Client {
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), HTTP: &http.Client{Timeout: 10 * time.Minute}}
}

// AnalyzeFile streams a local file without loading it into memory.
func (c *Client) AnalyzeFile(ctx context.Context, path string) (*Result, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return nil, err
	}

	if !info.Mode().IsRegular() || info.Size() == 0 {
		return nil, fmt.Errorf("expected a non-empty regular audio file")
	}

	return c.Analyze(ctx, f, info.Size())
}

// Analyze streams raw audio. size is -1 when unknown (chunked upload).
func (c *Client) Analyze(ctx context.Context, audio io.Reader, size int64) (*Result, error) {
	if audio == nil || size == 0 || size < -1 {
		return nil, fmt.Errorf("invalid audio reader or size")
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.url("/v1/analyze"), audio)
	if err != nil {
		return nil, err
	}

	req.Header.Set("Content-Type", "application/octet-stream")
	req.ContentLength = size

	var result Result
	if err := c.do(req, &result); err != nil {
		return nil, err
	}

	if result.Features == nil {
		return nil, fmt.Errorf("librosa: answer without features")
	}

	return &result, nil
}

// Health reports the process is alive.
func (c *Client) Health(ctx context.Context) (*Health, error) {
	return c.get(ctx, "/health")
}

// Ready reports the service is warmed up; an *APIError with 503 before that.
func (c *Client) Ready(ctx context.Context) (*Health, error) {
	return c.get(ctx, "/ready")
}

// get reads a status route.
func (c *Client) get(ctx context.Context, path string) (*Health, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.url(path), nil)
	if err != nil {
		return nil, err
	}

	var result Health
	if err := c.do(req, &result); err != nil {
		return nil, err
	}

	return &result, nil
}

// url of a route.
func (c *Client) url(path string) string {
	return strings.TrimRight(c.BaseURL, "/") + path
}

// do sends the request and decodes the answer or the error.
func (c *Client) do(req *http.Request, dst any) error {
	h := c.HTTP
	if h == nil {
		h = http.DefaultClient
	}

	req.Header.Set("Accept", "application/json")
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}

	resp, err := h.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		e := &APIError{StatusCode: resp.StatusCode, Message: strings.TrimSpace(string(body)), RetryAfter: resp.Header.Get("Retry-After")}

		var answer struct {
			Error struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(body, &answer) == nil && answer.Error.Code != "" {
			e.Code, e.Message = answer.Error.Code, answer.Error.Message
		}

		return e
	}

	return json.NewDecoder(io.LimitReader(resp.Body, 16<<20)).Decode(dst)
}

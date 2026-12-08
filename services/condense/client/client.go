// Package client is the Go HTTP client of the condense service: it
// finds the parts of a track that repeat and answers with the cut list
// of a shorter version that keeps one representative part of every
// group. The service returns times only; the audio is cut by the caller
// from the original.
package client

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

// Client talks to one condense service.
type Client struct {
	BaseURL string
	APIKey  string // optional bearer token (CONDENSE_API_KEY of the service)
	HTTP    *http.Client
}

// Options of one analysis; a zero value is the default of the service.
type Options struct {
	BlockSeconds   float64 // length of the compared sequences, 5 to 15 seconds
	Threshold      float64 // similarity from which two sequences are a repeat, 0 to 1
	MinKeepSeconds float64 // the kept parts are never shorter than this in total
}

// Segment is one kept part of the track, in seconds of the original.
// Segments never overlap and are ordered by Start.
type Segment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Group int     `json:"group"` // the group of repeats it stands for

	// Rank orders the segments for a duration limit: 1 is kept first.
	// Ranks are unique and go from 1 to the number of segments.
	Rank int `json:"rank"`

	Repeats int     `json:"repeats"` // how many times the group sounds in the track, 1: unique
	Covers  float64 `json:"covers"`  // seconds of the track this segment stands for, its own included
}

// Range is a part of the track in seconds.
type Range struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

// Group is one group of parts that sound alike.
type Group struct {
	ID         int     `json:"id"`
	Repeats    int     `json:"repeats"`
	Seconds    float64 `json:"seconds"`    // total length of the members
	Similarity float64 `json:"similarity"` // mean similarity of the members to the kept one, 1 for a unique part
	Members    []Range `json:"members"`    // every occurrence, the kept one included
}

// Result is the answer of POST /v1/condense.
type Result struct {
	Engine    string `json:"engine"`
	Version   string `json:"version"`
	ElapsedMS int64  `json:"elapsed_ms"`

	Duration         float64  `json:"duration"`          // seconds of the received audio
	CondensedSeconds float64  `json:"condensed_seconds"` // total length of Segments
	Ratio            float64  `json:"ratio"`             // CondensedSeconds / Duration
	Tempo            *float64 `json:"tempo"`             // BPM the cuts are aligned to, null when no beat was found
	BlockSeconds     float64  `json:"block_seconds"`     // the length of the compared sequences that was used
	Threshold        float64  `json:"threshold"`

	Segments []Segment `json:"segments"`
	Groups   []Group   `json:"groups"`
	Warnings []string  `json:"warnings"`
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
	return fmt.Sprintf("condense http %d: %s: %s", e.StatusCode, e.Code, e.Message)
}

// New is a client of the service at baseURL.
func New(baseURL string) *Client {
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), HTTP: &http.Client{Timeout: 10 * time.Minute}}
}

// CondenseFile streams a local file without loading it into memory.
func (c *Client) CondenseFile(ctx context.Context, path string, o Options) (*Result, error) {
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

	return c.Condense(ctx, f, info.Size(), o)
}

// Condense streams raw audio. size is -1 when unknown (chunked upload).
func (c *Client) Condense(ctx context.Context, audio io.Reader, size int64, o Options) (*Result, error) {
	if audio == nil || size == 0 || size < -1 {
		return nil, fmt.Errorf("invalid audio reader or size")
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.url("/v1/condense")+o.query(), audio)
	if err != nil {
		return nil, err
	}

	req.Header.Set("Content-Type", "application/octet-stream")
	req.ContentLength = size

	var result Result
	if err := c.do(req, &result); err != nil {
		return nil, err
	}

	if err := result.Valid(); err != nil {
		return nil, err
	}

	return &result, nil
}

// query are the options as a query string, empty for the defaults.
func (o Options) query() string {
	q := url.Values{}
	if o.BlockSeconds > 0 {
		q.Set("block_seconds", strconv.FormatFloat(o.BlockSeconds, 'f', -1, 64))
	}
	if o.Threshold > 0 {
		q.Set("threshold", strconv.FormatFloat(o.Threshold, 'f', -1, 64))
	}
	if o.MinKeepSeconds > 0 {
		q.Set("min_keep_seconds", strconv.FormatFloat(o.MinKeepSeconds, 'f', -1, 64))
	}

	if len(q) == 0 {
		return ""
	}

	return "?" + q.Encode()
}

// Valid checks the cut list: segments inside the track, ordered, not
// overlapping, with unique ranks from 1.
func (r *Result) Valid() error {
	if r.Duration <= 0 {
		return fmt.Errorf("condense: answer without a duration")
	}
	if len(r.Segments) == 0 {
		return fmt.Errorf("condense: answer without segments")
	}

	ranks := make(map[int]bool, len(r.Segments))
	end := 0.0
	for i, s := range r.Segments {
		// a millisecond of slack for the rounding of the service
		if s.Start < 0 || s.End <= s.Start || s.End > r.Duration+0.001 {
			return fmt.Errorf("condense: segment %d is outside the track", i)
		}
		if s.Start < end-0.001 {
			return fmt.Errorf("condense: segment %d overlaps the previous one", i)
		}
		if s.Rank < 1 || s.Rank > len(r.Segments) || ranks[s.Rank] {
			return fmt.Errorf("condense: segment %d has a bad rank", i)
		}

		ranks[s.Rank] = true
		end = s.End
	}

	return nil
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

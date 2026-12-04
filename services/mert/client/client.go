// Package mert is the Go client of the MERT service (services/mert):
// one music embedding per track and, on request, per segment. Standard
// library only.
package mert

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
	"time"
)

// ScoreCosine is the score type of every similarity of the service: a
// cosine similarity of two vectors of the same space, never a probability.
const ScoreCosine = "cosine_similarity"

// LayerMean is the default layer choice: the plain mean of all hidden
// states (the transformer input and every layer).
const LayerMean = "mean"

// Client of one MERT service.
type Client struct {
	base string
	key  string
	http *http.Client
}

// New creates a client; hc may be nil.
func New(base, key string, hc *http.Client) (*Client, error) {
	u, err := url.Parse(base)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.RawQuery != "" || u.Fragment != "" || u.User != nil {
		return nil, errors.New("mert: invalid base url")
	}

	if hc == nil {
		hc = &http.Client{Timeout: 15 * time.Minute}
	}

	return &Client{base: strings.TrimRight(base, "/"), key: key, http: hc}, nil
}

// Layer is the layer choice of a result: "mean" or a hidden state index
// (the service answers a string for the mean and a number for an index).
type Layer string

// UnmarshalJSON reads "mean" or 7.
func (a *Layer) UnmarshalJSON(b []byte) error {
	var s string
	if json.Unmarshal(b, &s) == nil {
		*a = Layer(s)
		return nil
	}

	var n int
	err := json.Unmarshal(b, &n)
	if err != nil {
		return errors.New("mert: layer is neither a string nor a number")
	}

	*a = Layer(strconv.Itoa(n))

	return nil
}

// Info of the loaded model.
type Info struct {
	ServiceVersion string  `json:"service_version"`
	Model          string  `json:"model"`
	Revision       string  `json:"revision"` // full commit of the model repository
	Reviewed       bool    `json:"reviewed"` // the files match the reviewed hashes
	Device         string  `json:"device"`
	Dimensions     int     `json:"dimensions"`
	SampleRate     int     `json:"sample_rate"`
	Layers         int     `json:"layers"` // hidden states: transformer input + layers
	WindowSeconds  float64 `json:"window_seconds"`
	MaxSegments    int     `json:"max_segments"`
	SilenceDBFS    float64 `json:"silence_dbfs"` // windows with a lower RMS are left out
	MaxSeconds     int     `json:"max_seconds"`
	MaxUploadBytes int64   `json:"max_upload_bytes"`
	License        string  `json:"license"` // of the weights
}

// Options of a request. Zero values take the service defaults: the mean
// of all hidden states, 5 second windows, unit vectors, no segments.
type Options struct {
	Layer          string  // "mean", "last" or an index "0".."12"
	WindowSeconds  float64 // 1..30
	Segments       bool    // the vectors of the segments too
	SegmentSeconds float64 // length of a segment, 30 by default
	Raw            bool    // do not L2 normalize
}

// Segment is a run of windows pooled into one vector; seconds of the
// uploaded file.
type Segment struct {
	Start             float64   `json:"start"`
	End               float64   `json:"end"`
	Windows           int       `json:"windows"`
	Frames            int       `json:"frames"`
	SimilarityToTrack float64   `json:"similarity_to_track"` // cosine
	Embedding         []float32 `json:"embedding"`
}

// Similarity says how alike the windows of the track are (cosine).
type Similarity struct {
	ScoreType    string   `json:"score_type"`
	ToTrackMean  float64  `json:"to_track_mean"`
	ToTrackMin   float64  `json:"to_track_min"`
	ToTrackStd   float64  `json:"to_track_std"`
	AdjacentMean *float64 `json:"adjacent_mean"` // null with one window
	AdjacentMin  *float64 `json:"adjacent_min"`
}

// Result of an embed request.
type Result struct {
	ServiceVersion   string      `json:"service_version"`
	Model            string      `json:"model"`
	Revision         string      `json:"revision"`
	Device           string      `json:"device"`
	SampleRate       int         `json:"sample_rate"`
	Duration         float64     `json:"duration"` // seconds embedded
	Layer            Layer       `json:"layer"`
	Layers           int         `json:"layers"`
	Dimensions       int         `json:"dimensions"`
	WindowSeconds    float64     `json:"window_seconds"`
	Windows          int         `json:"windows"`        // windows pooled
	WindowsSilent    int         `json:"windows_silent"` // windows left out as silence
	Frames           int         `json:"frames"`         // model frames pooled, 75 per second
	Normalized       bool        `json:"normalized"`
	Pooling          string      `json:"pooling"`
	Norm             float64     `json:"norm"` // L2 norm of the track vector before normalization
	Embedding        []float32   `json:"embedding"`
	WindowSimilarity *Similarity `json:"window_similarity"`
	Segments         []Segment   `json:"segments"`
	ElapsedMS        int64       `json:"elapsed_ms"`
}

// Error is an error answer of the service.
type Error struct {
	Status     int
	Code       string
	Message    string
	RetryAfter string
}

// Error text.
func (a *Error) Error() string {
	return fmt.Sprintf("mert: http %d %s: %s", a.Status, a.Code, a.Message)
}

// do sends a request and decodes the answer into out.
func (a *Client) do(req *http.Request, out any) error {
	req.Header.Set("Accept", "application/json")
	if a.key != "" {
		req.Header.Set("Authorization", "Bearer "+a.key)
	}

	res, err := a.http.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()

	if res.StatusCode < 200 || res.StatusCode > 299 {
		body, _ := io.ReadAll(io.LimitReader(res.Body, 8192))

		var e struct {
			Error struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(body, &e) != nil || e.Error.Message == "" {
			e.Error.Message = strings.TrimSpace(string(body))
		}

		return &Error{Status: res.StatusCode, Code: e.Error.Code, Message: e.Error.Message, RetryAfter: res.Header.Get("Retry-After")}
	}

	return json.NewDecoder(io.LimitReader(res.Body, 64<<20)).Decode(out)
}

// Ready reports whether the service is up with the model loaded.
func (a *Client) Ready(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.base+"/readyz", nil)
	if err != nil {
		return err
	}

	var v struct {
		Status string `json:"status"`
	}
	err = a.do(req, &v)
	if err != nil {
		return err
	}

	if v.Status != "ready" {
		return fmt.Errorf("mert: not ready: %q", v.Status)
	}

	return nil
}

// Info of the service.
func (a *Client) Info(ctx context.Context) (*Info, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.base+"/v1/info", nil)
	if err != nil {
		return nil, err
	}

	var v Info
	err = a.do(req, &v)
	if err != nil {
		return nil, err
	}

	return &v, nil
}

// Embed uploads size bytes of audio from r and returns the track vector
// and, with o.Segments, the vectors of its segments. The body is not
// replayable: the caller retries with a new reader.
func (a *Client) Embed(ctx context.Context, r io.Reader, size int64, o Options) (*Result, error) {
	if r == nil || size <= 0 {
		return nil, errors.New("mert: no audio")
	}

	q := url.Values{}
	if o.Layer != "" {
		q.Set("layer", o.Layer)
	}
	if o.WindowSeconds > 0 {
		q.Set("window_seconds", strconv.FormatFloat(o.WindowSeconds, 'f', -1, 64))
	}
	if o.Segments {
		q.Set("segments", "true")
	}
	if o.SegmentSeconds > 0 {
		q.Set("segment_seconds", strconv.FormatFloat(o.SegmentSeconds, 'f', -1, 64))
	}
	if o.Raw {
		q.Set("normalize", "false")
	}

	target := a.base + "/v1/embed"
	if len(q) > 0 {
		target += "?" + q.Encode()
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, io.LimitReader(r, size))
	if err != nil {
		return nil, err
	}
	req.ContentLength = size
	req.Header.Set("Content-Type", "application/octet-stream")

	var v Result
	err = a.do(req, &v)
	if err != nil {
		return nil, err
	}

	err = Valid(v.Embedding, v.Dimensions)
	if err != nil {
		return nil, err
	}

	for _, s := range v.Segments {
		err = Valid(s.Embedding, v.Dimensions)
		if err != nil {
			return nil, err
		}
	}

	return &v, nil
}

// EmbedFile is Embed of a local file.
func (a *Client) EmbedFile(ctx context.Context, path string, o Options) (*Result, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, err
	}

	return a.Embed(ctx, f, st.Size(), o)
}

// Valid checks the length of a vector and that it has no NaN or Inf.
func Valid(v []float32, dimensions int) error {
	if dimensions <= 0 || len(v) != dimensions {
		return fmt.Errorf("mert: vector of %d values, %d expected", len(v), dimensions)
	}

	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return errors.New("mert: vector has NaN or Inf")
		}
	}

	return nil
}

// Cosine is the cosine similarity of two vectors of the same space.
func Cosine(a, b []float32) (float64, error) {
	if len(a) == 0 || len(a) != len(b) {
		return 0, errors.New("mert: vectors of different length")
	}

	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}

	if na == 0 || nb == 0 {
		return 0, errors.New("mert: zero vector")
	}

	return dot / math.Sqrt(na*nb), nil
}

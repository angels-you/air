// Package client talks to the allinone service (services/allinone): music
// structure analysis with the All-In-One model.
package client

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/angels-you/air/services/structure"
)

// Segment is one section of the track, times in seconds of the upload.
type Segment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Label string  `json:"label"` // start, end, intro, outro, break, bridge, inst, solo, verse, chorus

	// Confidence is the mean softmax probability of the label over the
	// section; Boundary is the peak boundary activation at its start.
	// Model scores, not calibrated probabilities.
	Confidence *float64 `json:"confidence"`
	Boundary   *float64 `json:"boundary"`
}

// Result is the answer of POST /v1/analyze.
type Result struct {
	Model        string  `json:"model"`
	Version      string  `json:"version"`   // version of all-in-one-infer
	Separator    string  `json:"separator"` // demucs model run inside, uploaded_stems for AnalyzeStems
	Device       string  `json:"device"`
	Duration     float64 `json:"duration"` // seconds decoded
	ProcessingMS int64   `json:"processing_ms"`

	BPM           *float64  `json:"bpm"`            // most frequent beat interval as whole bpm; null under 2 beats
	Beats         []float64 `json:"beats"`          // seconds
	Downbeats     []float64 `json:"downbeats"`      // seconds
	BeatPositions []int     `json:"beat_positions"` // position of every beat in its bar, 1 is the downbeat

	// mean beat and downbeat activation at the decoded beats, 0..1
	BeatStrength     *float64 `json:"beat_strength"`
	DownbeatStrength *float64 `json:"downbeat_strength"`

	Segments []Segment `json:"segments"`
}

// Health is the answer of /healthz and /readyz.
type Health struct {
	Status      string  `json:"status"` // ok, ready, loading, failed
	Model       string  `json:"model"`
	Version     string  `json:"version"`
	Separator   string  `json:"separator"`
	Device      string  `json:"device"`
	ModelLoaded bool    `json:"model_loaded"`
	Loading     bool    `json:"loading"`
	Busy        bool    `json:"busy"`
	Error       string  `json:"error"`
	PeakRSSMB   float64 `json:"peak_rss_mb"`
}

// Error is an error answer of the service.
type Error struct {
	Status     int    // http status
	Code       string // busy, not_ready, model_unavailable, invalid_audio, too_short, too_long, too_large, ...
	Message    string
	RetryAfter string
}

// Error text.
func (e *Error) Error() string {
	return fmt.Sprintf("allinone: http %d %s: %s", e.Status, e.Code, e.Message)
}

// Client of one allinone service.
type Client struct {
	BaseURL string
	APIKey  string
	HTTP    *http.Client
}

// New client; an analysis of a long track takes minutes on CPU.
func New(baseURL string) *Client {
	return &Client{
		BaseURL: strings.TrimRight(baseURL, "/"),
		HTTP: &http.Client{
			Timeout:       30 * time.Minute,
			CheckRedirect: func(req *http.Request, via []*http.Request) error { return http.ErrUseLastResponse },
		},
	}
}

// request sends one call and decodes the json answer into out.
func (a *Client) request(ctx context.Context, method, path string, body io.Reader, kind string, size int64, out any) error {
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(a.BaseURL, "/")+path, body)
	if err != nil {
		return err
	}

	if body != nil {
		req.Header.Set("Content-Type", kind)
		if size > 0 {
			req.ContentLength = size
		}
	}
	if a.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+a.APIKey)
	}
	req.Header.Set("Accept", "application/json")

	h := a.HTTP
	if h == nil {
		h = New(a.BaseURL).HTTP
	}

	res, err := h.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()

	if res.StatusCode < 200 || res.StatusCode >= 300 {
		b, _ := io.ReadAll(io.LimitReader(res.Body, 8192))
		return failure(res, b, out)
	}

	return json.NewDecoder(io.LimitReader(res.Body, 32<<20)).Decode(out)
}

// failure reads {"error":{"code","message"}}; /readyz answers 503 with
// the health body, which is decoded into out as well.
func failure(res *http.Response, body []byte, out any) error {
	e := &Error{Status: res.StatusCode, RetryAfter: res.Header.Get("Retry-After")}

	var wrap struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &wrap) == nil && wrap.Error.Code != "" {
		e.Code, e.Message = wrap.Error.Code, wrap.Error.Message
		return e
	}

	if h, ok := out.(*Health); ok && json.Unmarshal(body, h) == nil && h.Status != "" {
		e.Code, e.Message = "not_ready", "model is "+h.Status
		if h.Error != "" {
			e.Code, e.Message = "model_unavailable", h.Error
		}
		return e
	}

	e.Message = strings.TrimSpace(string(body))
	return e
}

// Analyze uploads the audio and returns beats and sections.
func (a *Client) Analyze(ctx context.Context, audio io.Reader) (*Result, error) {
	return a.analyze(ctx, audio, 0)
}

// analyze is Analyze with a known body size.
func (a *Client) analyze(ctx context.Context, audio io.Reader, size int64) (*Result, error) {
	if audio == nil {
		return nil, errors.New("allinone: nil audio")
	}

	var out Result
	if err := a.request(ctx, http.MethodPost, "/v1/analyze", audio, "application/octet-stream", size, &out); err != nil {
		return nil, err
	}

	return &out, nil
}

// AnalyzeFile uploads a file.
func (a *Client) AnalyzeFile(ctx context.Context, path string) (*Result, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var size int64
	if st, err := f.Stat(); err == nil {
		size = st.Size()
	}

	return a.analyze(ctx, f, size)
}

// Structure is the common structure interface of AIR over /v1/analyze:
// Client is a structure.Recognizer. The labels become the section types
// of AIR: "inst" is instrumental, and "start" and "end" of the model, the
// silence before and after the music, are silence.
func (a *Client) Structure(ctx context.Context, path string) (*structure.Result, error) {
	r, err := a.AnalyzeFile(ctx, path)
	if err != nil {
		return nil, err
	}

	out := &structure.Result{
		Provider: "allinone", Duration: r.Duration, Segments: make([]structure.Segment, 0, len(r.Segments)),
		Model: r.Model, Version: r.Version, Device: r.Device, ProcessingMS: r.ProcessingMS,
	}

	for _, s := range r.Segments {
		out.Segments = append(out.Segments, structure.Segment{Start: s.Start, End: s.End, Label: s.Label, Confidence: s.Confidence})
	}

	out.Segments = structure.Clean(out.Segments)

	return out, nil
}

// Stems are the files of the four htdemucs stems of one track.
type Stems struct {
	Bass   string
	Drums  string
	Other  string
	Vocals string
}

// AnalyzeStems uploads the stems an earlier htdemucs run made, so the
// service skips its own separation, most of the time of Analyze. The
// files are streamed, not held in memory.
func (a *Client) AnalyzeStems(ctx context.Context, stems Stems) (*Result, error) {
	parts := []struct{ name, path string }{
		{"bass", stems.Bass}, {"drums", stems.Drums}, {"other", stems.Other}, {"vocals", stems.Vocals},
	}

	files := make([]*os.File, 0, len(parts))
	defer func() {
		for _, f := range files {
			f.Close()
		}
	}()

	for _, p := range parts {
		f, err := os.Open(p.path)
		if err != nil {
			return nil, fmt.Errorf("allinone: stem %s: %w", p.name, err)
		}
		files = append(files, f)
	}

	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)

	go func() {
		for i, p := range parts {
			w, err := mw.CreateFormFile(p.name, p.name+".wav")
			if err == nil {
				_, err = io.Copy(w, files[i])
			}
			if err != nil {
				pw.CloseWithError(err)
				return
			}
		}

		pw.CloseWithError(mw.Close())
	}()
	defer pr.Close()

	var out Result
	if err := a.request(ctx, http.MethodPost, "/v1/analyze-stems", pr, mw.FormDataContentType(), 0, &out); err != nil {
		return nil, err
	}

	return &out, nil
}

// Health is the liveness of the process.
func (a *Client) Health(ctx context.Context) (*Health, error) {
	var out Health
	if err := a.request(ctx, http.MethodGet, "/healthz", nil, "", 0, &out); err != nil {
		return nil, err
	}

	return &out, nil
}

// Ready reports the model loaded; an *Error with code not_ready or
// model_unavailable otherwise.
func (a *Client) Ready(ctx context.Context) (*Health, error) {
	var out Health
	if err := a.request(ctx, http.MethodGet, "/readyz", nil, "", 0, &out); err != nil {
		return &out, err
	}

	return &out, nil
}

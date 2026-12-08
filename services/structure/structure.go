// Package structure is the common interface of the services that find
// the sections of a track: intro, verse, chorus, bridge, outro.
//
// A service of this kind answers POST /v1/structure, the raw bytes of an
// audio file in the body, with one JSON object:
//
//	{
//	  "provider": "songformer",
//	  "duration": 190.5,
//	  "segments": [
//	    {"start": 0, "end": 14, "label": "intro"},
//	    {"start": 14, "end": 42, "label": "verse"}
//	  ]
//	}
//
// Times are seconds of the uploaded file. The segments are in order, do
// not overlap and cover the track from 0 to duration. The labels are the
// section types of AIR (models/section): intro, verse, pre, chorus,
// bridge, instrumental, solo, break, outro, silence, unknown. A service
// may add fields (model, version, device, processing_ms, a confidence of
// a segment); nothing but provider, duration and segments is required.
//
// GET /readyz answers 200 when the model is loaded and 503 otherwise;
// errors are {"error": {"code", "message"}}.
//
// Any service that speaks this is a provider of AIR without new code:
// Client is its Go client and Recognizer the interface the adapter of
// internal/providers/local takes. A model with its own API joins by
// implementing Recognizer over it, as services/allinone/client does.
package structure

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/angels-you/air/models/section"
)

// The labels of a segment: the section types of AIR (models/section).
const (
	Intro        = string(section.Intro)
	Verse        = string(section.Verse)
	Pre          = string(section.Pre) // the transition from a verse to a chorus
	Chorus       = string(section.Chorus)
	Bridge       = string(section.Bridge)
	Instrumental = string(section.Instrumental)
	Solo         = string(section.Solo)
	Break        = string(section.Break)
	Outro        = string(section.Outro)
	Silence      = string(section.Silence)
	Unknown      = string(section.Unknown)
)

// aliases are the names structure models give the section types: inst and
// pre-chorus of SongFormer and All-In-One, start and end of All-In-One
// (the silence before and after the music).
var aliases = map[string]section.Type{
	"inst":       section.Instrumental,
	"pre-chorus": section.Pre,
	"pre_chorus": section.Pre,
	"pre chorus": section.Pre,
	"prechorus":  section.Pre,
	"start":      section.Silence,
	"end":        section.Silence,
}

// Type is the section type of a label of any structure model: a type as
// it is, a known name of a model translated, anything else unknown.
func Type(label string) section.Type {
	label = strings.ToLower(strings.TrimSpace(label))

	if t := section.Type(label); t.Valid() {
		return t
	}
	if t, ok := aliases[label]; ok {
		return t
	}

	return section.Unknown
}

// Segment is one section of the track.
type Segment struct {
	Start float64 `json:"start"` // seconds
	End   float64 `json:"end"`   // seconds
	Label string  `json:"label"`

	// Confidence is a score of the model for the label, when it gives
	// one: comparable inside one model only, never a probability to
	// compare between providers.
	Confidence *float64 `json:"confidence,omitempty"`
}

// Result is the structure of one track.
type Result struct {
	Provider string    `json:"provider"`
	Duration float64   `json:"duration"` // seconds of audio analyzed
	Segments []Segment `json:"segments"`

	// what a service may add
	Model        string `json:"model,omitempty"`
	Version      string `json:"version,omitempty"`
	Device       string `json:"device,omitempty"`
	ProcessingMS int64  `json:"processing_ms,omitempty"`
}

// Recognizer finds the structure of an audio file.
type Recognizer interface {
	Structure(ctx context.Context, path string) (*Result, error)
}

// Clean returns the usable segments in order, their labels as section
// types (Type); segments without a label, with times that are not finite,
// negative or not increasing are dropped; a start before the end of the
// segment before it is moved to that end.
func Clean(list []Segment) []Segment {
	out := make([]Segment, 0, len(list))

	for _, s := range list {
		if strings.TrimSpace(s.Label) == "" || !finite(s.Start) || !finite(s.End) || s.Start < 0 || !(s.End > s.Start) {
			continue
		}
		s.Label = string(Type(s.Label))

		if s.Confidence != nil && !finite(*s.Confidence) {
			s.Confidence = nil
		}

		out = append(out, s)
	}

	sort.SliceStable(out, func(i, j int) bool { return out[i].Start < out[j].Start })

	kept := out[:0]
	for _, s := range out {
		if n := len(kept); n > 0 && s.Start < kept[n-1].End {
			s.Start = kept[n-1].End
			if !(s.End > s.Start) {
				continue
			}
		}

		kept = append(kept, s)
	}

	return kept
}

// finite reports a number that is not NaN or Inf.
func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// Health is the answer of /healthz and /readyz.
type Health struct {
	Status   string `json:"status"` // ok, ready, loading, failed
	Provider string `json:"provider"`
	Model    string `json:"model"`
	Version  string `json:"version"`
	Device   string `json:"device"`
	Error    string `json:"error"`
}

// Error is an error answer of a service.
type Error struct {
	Status     int    // http status
	Code       string // busy, not_ready, model_unavailable, invalid_audio, too_short, too_long, too_large, ...
	Message    string
	RetryAfter string
}

// Error text.
func (e *Error) Error() string {
	return fmt.Sprintf("structure: http %d %s: %s", e.Status, e.Code, e.Message)
}

// Client of one service with the common interface.
type Client struct {
	BaseURL string
	APIKey  string
	HTTP    *http.Client
}

// New client. A track takes seconds on a GPU and minutes on a CPU: the
// timeout is long, set HTTP.Timeout for a shorter one.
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
func (a *Client) request(ctx context.Context, method, path string, body io.Reader, size int64, out any) error {
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(a.BaseURL, "/")+path, body)
	if err != nil {
		return err
	}

	if body != nil {
		req.Header.Set("Content-Type", "application/octet-stream")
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

	return json.NewDecoder(io.LimitReader(res.Body, 8<<20)).Decode(out)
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

// Recognize uploads the audio and returns its structure; size is the
// length of the body when it is known, else 0.
func (a *Client) Recognize(ctx context.Context, audio io.Reader, size int64) (*Result, error) {
	if audio == nil {
		return nil, errors.New("structure: nil audio")
	}

	var out Result
	if err := a.request(ctx, http.MethodPost, "/v1/structure", audio, size, &out); err != nil {
		return nil, err
	}

	if out.Segments == nil {
		out.Segments = []Segment{}
	}

	return &out, nil
}

// Structure uploads a file: Client is a Recognizer.
func (a *Client) Structure(ctx context.Context, path string) (*Result, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var size int64
	if st, err := f.Stat(); err == nil {
		size = st.Size()
	}

	return a.Recognize(ctx, f, size)
}

// Health is the liveness of the process.
func (a *Client) Health(ctx context.Context) (*Health, error) {
	var out Health
	if err := a.request(ctx, http.MethodGet, "/healthz", nil, 0, &out); err != nil {
		return nil, err
	}

	return &out, nil
}

// Ready reports the model loaded; an *Error with code not_ready or
// model_unavailable otherwise.
func (a *Client) Ready(ctx context.Context) (*Health, error) {
	var out Health
	if err := a.request(ctx, http.MethodGet, "/readyz", nil, 0, &out); err != nil {
		return &out, err
	}

	return &out, nil
}

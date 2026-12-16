// Package clap is the Go client of the CLAP service (services/clap):
// audio embeddings and zero-shot tags of one track. Standard library only.
package clap

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// ScoreCosine is the score type of the tags: the cosine similarity of
// the label text and the audio, a rank inside a dictionary, never a
// probability.
const ScoreCosine = "cosine_similarity"

// Client of one CLAP service.
type Client struct {
	base string
	key  string
	http *http.Client
}

// New creates a client; hc may be nil.
func New(base, key string, hc *http.Client) (*Client, error) {
	u, err := url.Parse(base)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.RawQuery != "" || u.Fragment != "" || u.User != nil {
		return nil, errors.New("clap: invalid base url")
	}

	if hc == nil {
		hc = &http.Client{Timeout: 10 * time.Minute}
	}

	return &Client{base: strings.TrimRight(base, "/"), key: key, http: hc}, nil
}

// Info of the loaded model.
type Info struct {
	Bundle         string  `json:"bundle,omitempty"`
	ServiceVersion string  `json:"service_version"`
	Model          string  `json:"model"`
	Revision       string  `json:"revision"`
	Dimensions     int     `json:"dimensions"`
	Device         string  `json:"device"`
	SampleRate     int     `json:"sample_rate"`
	WindowSeconds  float64 `json:"window_seconds"`
	CachedPrompts  int     `json:"cached_prompts"`
}

// Label is one entry of a zero-shot dictionary.
type Label struct {
	Label  string `json:"label"`
	Prompt string `json:"prompt"`
}

// Options of an audio request. Zero values take the service defaults
// (10 second windows, 2 seconds overlap, top 10).
type Options struct {
	SegmentSeconds  float64            `json:"segment_seconds,omitempty"`
	SegmentOverlap  *float64           `json:"segment_overlap,omitempty"`
	IncludeSegments bool               `json:"include_segments,omitempty"`
	Top             int                `json:"top,omitempty"`
	Dictionaries    map[string][]Label `json:"dictionaries,omitempty"`
}

// Segment is one analyzed window, seconds of the uploaded file.
type Segment struct {
	Start     float64   `json:"start"`
	End       float64   `json:"end"`
	Embedding []float32 `json:"embedding,omitempty"`
}

// Tag is one ranked label.
type Tag struct {
	Label   string  `json:"label"`
	Score   float64 `json:"score"`   // see ScoreType of the result
	Support float64 `json:"support"` // share of the windows with the label in their top 3
}

// Cohesion says how alike the windows are: the cosine of every window
// to the track vector.
type Cohesion struct {
	Mean float64 `json:"mean"`
	Min  float64 `json:"min"`
}

// Result of an audio request.
type Result struct {
	Info
	DurationSeconds float64          `json:"duration_seconds"`
	SegmentSeconds  float64          `json:"segment_seconds"`
	SegmentOverlap  float64          `json:"segment_overlap"`
	SegmentsUsed    int              `json:"segments_used"`
	Normalized      bool             `json:"normalized"`
	Aggregation     string           `json:"aggregation"`
	Embedding       []float32        `json:"embedding"`
	Cohesion        *Cohesion        `json:"cohesion"`
	Segments        []Segment        `json:"segments"`
	ScoreType       string           `json:"score_type,omitempty"`
	Tags            map[string][]Tag `json:"tags,omitempty"`
	Warnings        []string         `json:"warnings"`
	ElapsedMS       int64            `json:"elapsed_ms"`
}

// TextResult are text vectors of the audio space.
type TextResult struct {
	Info
	Normalized bool        `json:"normalized"`
	Texts      []string    `json:"texts"`
	Embeddings [][]float32 `json:"embeddings"`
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
	return fmt.Sprintf("clap: http %d %s: %s", a.Status, a.Code, a.Message)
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

// Health reports whether the service is up with the model loaded.
func (a *Client) Health(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.base+"/healthz", nil)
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

	if v.Status != "ok" {
		return fmt.Errorf("clap: not ready: %q", v.Status)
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

// EmbedText returns one unit vector per text, in the order of texts.
func (a *Client) EmbedText(ctx context.Context, texts []string) (*TextResult, error) {
	if len(texts) == 0 {
		return nil, errors.New("clap: no texts")
	}

	body, err := json.Marshal(map[string]any{"texts": texts})
	if err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.base+"/v1/embed/text", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	var v TextResult
	err = a.do(req, &v)
	if err != nil {
		return nil, err
	}

	if len(v.Embeddings) != len(texts) {
		return nil, errors.New("clap: text answer has a wrong number of vectors")
	}

	for _, e := range v.Embeddings {
		err = Valid(e, v.Dimensions)
		if err != nil {
			return nil, err
		}
	}

	return &v, nil
}

// Analyze uploads size bytes of audio from r and returns the track
// embedding, the windows and the ranked labels of every dictionary of o.
// The body is not replayable: the caller retries with a new reader.
func (a *Client) Analyze(ctx context.Context, r io.Reader, size int64, name string, o Options) (*Result, error) {
	var v Result
	if err := a.AnalyzeInto(ctx, r, size, name, o, &v); err != nil {
		return nil, err
	}
	err := Valid(v.Embedding, v.Dimensions)
	if err != nil {
		return nil, err
	}

	for _, s := range v.Segments {
		if s.Embedding == nil {
			continue
		}

		err = Valid(s.Embedding, v.Dimensions)
		if err != nil {
			return nil, err
		}
	}

	return &v, nil
}

// AnalyzeInto sends the same multipart request to a worker with a custom response envelope.
// The caller validates the decoded result, including any returned vectors.
func (a *Client) AnalyzeInto(ctx context.Context, r io.Reader, size int64, name string, o Options, out any) error {
	if r == nil || size <= 0 {
		return errors.New("clap: no audio")
	}

	options, err := json.Marshal(o)
	if err != nil {
		return err
	}

	// the multipart body around the file, so the length is known upfront
	var head bytes.Buffer
	w := multipart.NewWriter(&head)
	err = w.WriteField("options", string(options))
	if err != nil {
		return err
	}

	_, err = w.CreateFormFile("audio", filepath.Base(name))
	if err != nil {
		return err
	}

	tail := "\r\n--" + w.Boundary() + "--\r\n"

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.base+"/v1/analyze", io.MultiReader(&head, io.LimitReader(r, size), strings.NewReader(tail)))
	if err != nil {
		return err
	}
	req.ContentLength = int64(head.Len()) + size + int64(len(tail))
	req.Header.Set("Content-Type", w.FormDataContentType())

	return a.do(req, out)
}

// AnalyzeFile is Analyze of a local file.
func (a *Client) AnalyzeFile(ctx context.Context, path string, o Options) (*Result, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, err
	}

	return a.Analyze(ctx, f, st.Size(), path, o)
}

// Valid checks the length of a vector and that it has no NaN or Inf.
func Valid(v []float32, dimensions int) error {
	if dimensions <= 0 || len(v) != dimensions {
		return fmt.Errorf("clap: vector of %d values, want %d", len(v), dimensions)
	}

	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return errors.New("clap: vector has NaN or Inf")
		}
	}

	return nil
}

// Cosine of two vectors of the same model revision.
func Cosine(x, y []float32) (float64, error) {
	if len(x) == 0 || len(x) != len(y) {
		return 0, errors.New("clap: vectors of different lengths")
	}

	var dot, xx, yy float64
	for i := range x {
		f, g := float64(x[i]), float64(y[i])
		dot += f * g
		xx += f * f
		yy += g * g
	}

	if xx == 0 || yy == 0 || math.IsNaN(dot) || math.IsInf(dot, 0) {
		return 0, errors.New("clap: invalid vector")
	}

	return math.Max(-1, math.Min(1, dot/math.Sqrt(xx*yy))), nil
}

// LoadDictionaries reads the zero-shot dictionaries <dir>/<name>.json of
// the format {"version": "1", "labels": [{"label", "prompt"}]}. A missing
// or broken file is skipped and named in the second value.
func LoadDictionaries(dir string, names ...string) (map[string][]Label, []string) {
	out := map[string][]Label{}
	var missing []string

	for _, name := range names {
		var doc struct {
			Labels []Label `json:"labels"`
		}

		body, err := os.ReadFile(filepath.Join(dir, name+".json"))
		if err == nil {
			err = json.Unmarshal(body, &doc)
		}

		var list []Label
		seen := map[string]bool{}
		for _, l := range doc.Labels {
			l.Label, l.Prompt = strings.TrimSpace(l.Label), strings.TrimSpace(l.Prompt)
			if l.Label == "" || l.Prompt == "" || seen[l.Label] {
				continue
			}

			seen[l.Label] = true
			list = append(list, l)
		}

		if err != nil || len(list) == 0 {
			missing = append(missing, name)
			continue
		}

		out[name] = list
	}

	return out, missing
}

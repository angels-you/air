// Package client talks to the muq service (services/muq): MuQ and
// MuQ-MuLan embeddings of a track and MuQ-MuLan zero-shot tags.
package client

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Client of one muq service.
type Client struct {
	BaseURL string
	APIKey  string
	HTTP    *http.Client // no timeout by default: the context bounds a call
}

// New client of the service at url; key is the optional bearer token.
func New(url, key string) *Client {
	return &Client{BaseURL: strings.TrimRight(url, "/"), APIKey: key, HTTP: &http.Client{}}
}

// Model is a loaded checkpoint: the hub repository and its pinned commit.
type Model struct {
	ID       string `json:"id"`
	Revision string `json:"revision"`
}

// Label is one zero-shot label: the tag and the text scored for it.
type Label struct {
	Label  string `json:"label"`
	Prompt string `json:"prompt,omitempty"` // empty: the label itself
}

// Readiness is the answer of /readyz.
type Readiness struct {
	Status      string           `json:"status"`
	Device      string           `json:"device"`
	Threads     int              `json:"threads"`
	Version     string           `json:"version"` // of the muq package
	LoadSeconds *float64         `json:"load_seconds"`
	Models      map[string]Model `json:"models"` // muq, mulan
	Prompts     int              `json:"cached_prompts"`
}

// Segment is the vector of one window of the track.
type Segment struct {
	Start  float64   `json:"start"`
	End    float64   `json:"end"`
	Vector []float32 `json:"vector"`
}

// Cohesion says how alike the windows of a track are: the cosine of
// every window and the track vector.
type Cohesion struct {
	Mean float64 `json:"mean"`
	Min  float64 `json:"min"`
}

// Vector is the track embedding of one model.
type Vector struct {
	Model           string    `json:"model"`
	Revision        string    `json:"revision"`
	Layer           *int      `json:"layer"`  // muq: index of the pooled hidden state
	Layers          *int      `json:"layers"` // muq: hidden states of the model
	Dimensions      int       `json:"dimensions"`
	Normalized      bool      `json:"normalized"`
	Pooling         string    `json:"pooling"`
	WindowSeconds   float64   `json:"window_seconds"`
	Windows         int       `json:"windows"`
	Frames          *int      `json:"frames"` // muq: pooled frames
	AnalyzedSeconds float64   `json:"analyzed_seconds"`
	Cohesion        *Cohesion `json:"cohesion"` // mulan
	Vector          []float32 `json:"vector"`
	Segments        []Segment `json:"segments"`
}

// Score of one label: the cosine similarity of its prompt and the track
// (not a probability) and the share of the windows with the label in the
// top 3 of its set.
type Score struct {
	Label   string  `json:"label"`
	Score   float64 `json:"score"`
	Support float64 `json:"support"`
}

// Tags are the zero-shot scores of the track against the label sets.
type Tags struct {
	ScoreType  string             `json:"score_type"`  // cosine_similarity
	LabelsHash string             `json:"labels_hash"` // sha256 of the label sets sent
	TopK       int                `json:"top_k"`
	Sets       map[string][]Score `json:"sets"` // genres, moods, ...; best first
}

// Analysis is the answer of /v1/analyze.
type Analysis struct {
	Version    string           `json:"version"`
	Device     string           `json:"device"`
	SampleRate int              `json:"sample_rate"`
	Duration   float64          `json:"duration"`
	MuQ        *Vector          `json:"muq"`
	MuLan      *Vector          `json:"mulan"`
	Tags       *Tags            `json:"tags"`
	TimingsMS  map[string]int64 `json:"timings_ms"`
	ElapsedMS  int64            `json:"elapsed_ms"`
	Warnings   []string         `json:"warnings"`
}

// Texts is the answer of /v1/text: vectors of the MuQ-MuLan space.
type Texts struct {
	Model      string      `json:"model"`
	Revision   string      `json:"revision"`
	Dimensions int         `json:"dimensions"`
	Normalized bool        `json:"normalized"`
	Vectors    [][]float32 `json:"vectors"`
}

// Options of Analyze.
type Options struct {
	Labels   map[string][]Label // zero-shot label sets by name, nil: no tags
	Segments bool               // also return the vector of every window
	TopK     *int               // labels kept per set; nil is the service default, 0 all
}

// Error is an error answer of the service. Status 0 is a transport error.
type Error struct {
	Status  int
	Code    string
	Message string
}

// Error text.
func (e *Error) Error() string {
	if e.Status == 0 {
		return "muq: " + e.Message
	}

	return fmt.Sprintf("muq: http %d %s: %s", e.Status, e.Code, e.Message)
}

// do sends a request and decodes the json answer into out.
func (c *Client) do(ctx context.Context, method, path, contentType string, body io.Reader, out any) error {
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, body)
	if err != nil {
		return &Error{Message: err.Error()}
	}

	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}

	h := c.HTTP
	if h == nil {
		h = http.DefaultClient
	}

	res, err := h.Do(req)
	if err != nil {
		return &Error{Message: err.Error()}
	}
	defer res.Body.Close()

	if res.StatusCode < 200 || res.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(res.Body, 64<<10))
		e := &Error{Status: res.StatusCode}

		var body struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		}
		if json.Unmarshal(raw, &body) == nil && body.Message != "" {
			e.Code, e.Message = body.Code, body.Message
		} else {
			e.Message = strings.TrimSpace(string(raw))
		}

		return e
	}

	err = json.NewDecoder(io.LimitReader(res.Body, 256<<20)).Decode(out)
	if err != nil {
		return &Error{Status: res.StatusCode, Code: "bad_answer", Message: err.Error()}
	}

	return nil
}

// Ready asks whether the models are loaded.
func (c *Client) Ready(ctx context.Context) (*Readiness, error) {
	out := &Readiness{}
	err := c.do(ctx, http.MethodGet, "/readyz", "", nil, out)
	if err != nil {
		return nil, err
	}

	return out, nil
}

// Analyze streams the audio of src and returns both embeddings and the tags.
func (c *Client) Analyze(ctx context.Context, name string, src io.Reader, o Options) (*Analysis, error) {
	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)
	defer pr.Close()

	go func() {
		var err error
		defer func() { _ = pw.CloseWithError(err) }()

		err = mw.WriteField("segments", strconv.FormatBool(o.Segments))
		if err != nil {
			return
		}

		if len(o.Labels) > 0 {
			var raw []byte
			raw, err = json.Marshal(o.Labels)
			if err != nil {
				return
			}

			err = mw.WriteField("labels", string(raw))
			if err != nil {
				return
			}
		}

		if o.TopK != nil {
			err = mw.WriteField("top_k", strconv.Itoa(*o.TopK))
			if err != nil {
				return
			}
		}

		var part io.Writer
		part, err = mw.CreateFormFile("file", filepath.Base(name))
		if err != nil {
			return
		}

		_, err = io.Copy(part, src)
		if err != nil {
			return
		}

		err = mw.Close()
	}()

	out := &Analysis{}
	err := c.do(ctx, http.MethodPost, "/v1/analyze", mw.FormDataContentType(), pr, out)
	if err != nil {
		return nil, err
	}

	return out, nil
}

// AnalyzeFile is Analyze of a local file.
func (c *Client) AnalyzeFile(ctx context.Context, path string, o Options) (*Analysis, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, &Error{Message: err.Error()}
	}
	defer f.Close()

	return c.Analyze(ctx, path, f, o)
}

// Text embeds texts in the MuQ-MuLan space (text to music search).
func (c *Client) Text(ctx context.Context, texts []string) (*Texts, error) {
	body, err := json.Marshal(map[string][]string{"texts": texts})
	if err != nil {
		return nil, &Error{Message: err.Error()}
	}

	out := &Texts{}
	err = c.do(ctx, http.MethodPost, "/v1/text", "application/json", bytes.NewReader(body), out)
	if err != nil {
		return nil, err
	}

	return out, nil
}

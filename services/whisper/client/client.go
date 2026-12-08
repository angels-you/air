// Package whisper is the client of the whisper service (services/whisper):
// the language of the vocals of one audio file, or its lyrics, with
// faster-whisper.
package whisper

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// Client talks to one whisper container.
type Client struct {
	BaseURL string
	APIKey  string
	HTTP    *http.Client
}

// New is a client of the service at baseURL.
func New(baseURL string) *Client {
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), HTTP: &http.Client{Timeout: 15 * time.Minute}}
}

// Options of one transcription. The zero value is the tuned default of the
// service: language detection, word timestamps and the guards on, VAD as
// the service is configured (off: it cuts singing over a mix).
type Options struct {
	Language string // ISO 639 code, empty: detect
	Task     string // transcribe (default) or translate (to English)
	BeamSize int    // 0: the default of the service
	NoWords  bool   // skip word timestamps (faster)
	VAD      *bool  // the voice activity filter, nil: the default of the service
	NoGuard  bool   // keep the segments the hallucination guards would drop
}

// Word is one timed word.
type Word struct {
	Word        string   `json:"word"`
	Start       float64  `json:"start"` // seconds
	End         float64  `json:"end"`   // seconds
	Probability *float64 `json:"probability"`
}

// Segment is one timed line with the confidence measures of whisper.
type Segment struct {
	ID               int      `json:"id"`
	Start            float64  `json:"start"` // seconds
	End              float64  `json:"end"`   // seconds
	Text             string   `json:"text"`
	AvgLogProb       *float64 `json:"avg_logprob"`       // mean token log probability
	NoSpeechProb     *float64 `json:"no_speech_prob"`    // of the 30 s window of the segment
	CompressionRatio *float64 `json:"compression_ratio"` // gzip ratio of the text, high: a loop
	Temperature      *float64 `json:"temperature"`       // of the decoding that was accepted
	Confidence       *float64 `json:"confidence"`        // 0..1, mean word probability, not calibrated
	Words            []Word   `json:"words,omitempty"`
}

// Dropped is a segment a hallucination guard removed from the lyrics.
type Dropped struct {
	Start            float64  `json:"start"`
	End              float64  `json:"end"`
	Text             string   `json:"text"`
	Reason           string   `json:"reason"` // annotation, boilerplate, low_logprob, timing, compression, low_confidence, repeat, isolated, sparse
	AvgLogProb       *float64 `json:"avg_logprob"`
	NoSpeechProb     *float64 `json:"no_speech_prob"`
	CompressionRatio *float64 `json:"compression_ratio"`
}

// LanguageProb is one candidate of the language detection.
type LanguageProb struct {
	Language    string  `json:"language"`
	Probability float64 `json:"probability"`
}

// Result is the answer of POST /v1/transcribe.
type Result struct {
	Model       string `json:"model"`
	Version     string `json:"version"` // faster-whisper, ctranslate2 and the revision of the weights
	Device      string `json:"device"`
	ComputeType string `json:"compute_type"`
	Task        string `json:"task"`

	Available           bool           `json:"available"` // lyrics were recognized
	Language            *string        `json:"language"`
	LanguageProbability *float64       `json:"language_probability"` // null when the language was given
	Languages           []LanguageProb `json:"languages"`            // best candidates of the detection

	Duration      float64  `json:"duration"`       // seconds of the input
	SpeechSeconds *float64 `json:"speech_seconds"` // seconds the VAD kept, null without VAD
	SignalSeconds *float64 `json:"signal_seconds"` // seconds above the energy gate, null when all of it
	VocalSeconds  float64  `json:"vocal_seconds"`  // seconds covered by the kept segments

	Text             string   `json:"text"`                 // one line per segment
	Confidence       *float64 `json:"confidence"`           // 0..1, not calibrated
	AvgLogProb       *float64 `json:"avg_logprob"`          // duration weighted mean of the kept segments
	NoSpeechProb     *float64 `json:"no_speech_prob"`       // same
	CompressionRatio *float64 `json:"compression_ratio"`    // same
	WordProbability  *float64 `json:"word_probability"`     // mean word probability
	LowWords         *float64 `json:"low_confidence_words"` // share of words under 0.5
	WordCount        int      `json:"word_count"`

	Segments []Segment `json:"segments"`
	Dropped  []Dropped `json:"dropped"`
	Warnings []string  `json:"warnings"`

	ProcessingMS int64 `json:"processing_ms"`
}

// Window is one 30 s window the language was detected in.
type Window struct {
	Start       float64 `json:"start"`       // seconds
	End         float64 `json:"end"`         // seconds
	Language    string  `json:"language"`    // the best candidate of this window
	Probability float64 `json:"probability"` // its probability
}

// Language is the answer of POST /v1/language: the language of the
// vocals from a few windows, without a transcription. Whisper names a
// language for any sound: Available is false when the detection is not
// confident, and it does not prove there is a voice when it is true.
type Language struct {
	Model       string `json:"model"`
	Version     string `json:"version"`
	Device      string `json:"device"`
	ComputeType string `json:"compute_type"`

	Available           bool           `json:"available"`            // a language was detected with confidence
	Language            *string        `json:"language"`             // null when not available
	LanguageProbability *float64       `json:"language_probability"` // mean over the windows; null when not available
	Languages           []LanguageProb `json:"languages"`            // best candidates, kept even when not available
	Windows             []Window       `json:"windows"`              // the windows that were listened to

	Duration      float64  `json:"duration"`       // seconds of the input
	SignalSeconds *float64 `json:"signal_seconds"` // seconds above the energy gate, null when all of it
	Warnings      []string `json:"warnings"`

	ProcessingMS int64 `json:"processing_ms"`
}

// Ready is the answer of GET /readyz.
type Ready struct {
	Status      string `json:"status"`
	Model       string `json:"model"`
	Version     string `json:"version"`
	Device      string `json:"device"`
	ComputeType string `json:"compute_type"`
}

// APIError is an error answer of the service.
type APIError struct {
	StatusCode int
	Code       string // error code of the service: busy, invalid_audio, too_short, not_ready, ...
	Message    string
	RetryAfter string
}

// Error describes the answer.
func (e *APIError) Error() string {
	return fmt.Sprintf("whisper http %d %s: %s", e.StatusCode, e.Code, e.Message)
}

// request does one call and decodes the json answer into out.
func (c *Client) request(ctx context.Context, method, path string, body io.Reader, size int64, out any) error {
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.BaseURL, "/")+path, body)
	if err != nil {
		return err
	}

	req.Header.Set("Accept", "application/json")
	if body != nil {
		req.Header.Set("Content-Type", "application/octet-stream")
		if size > 0 {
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
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return apiError(resp.StatusCode, b, resp.Header.Get("Retry-After"))
	}

	return json.NewDecoder(resp.Body).Decode(out)
}

// apiError reads {"error": {"code", "message"}}, or keeps the text.
func apiError(status int, body []byte, retry string) *APIError {
	e := &APIError{StatusCode: status, Message: strings.TrimSpace(string(body)), RetryAfter: retry}

	var m struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &m) == nil && (m.Error.Code != "" || m.Error.Message != "") {
		e.Code, e.Message = m.Error.Code, m.Error.Message
	}

	return e
}

// Ready reports the loaded model; an error when it is not loaded.
func (c *Client) Ready(ctx context.Context) (*Ready, error) {
	var out Ready
	if err := c.request(ctx, http.MethodGet, "/readyz", nil, 0, &out); err != nil {
		return nil, err
	}

	if out.Status != "ready" {
		return nil, &APIError{StatusCode: http.StatusServiceUnavailable, Code: "not_ready", Message: "status " + out.Status}
	}

	return &out, nil
}

// Transcribe streams audio from a reader; size -1 means unknown. The caller owns the reader.
func (c *Client) Transcribe(ctx context.Context, audio io.Reader, size int64, opts Options) (*Result, error) {
	if audio == nil {
		return nil, errors.New("whisper: nil audio reader")
	}
	if opts.BeamSize < 0 || opts.BeamSize > 10 {
		return nil, errors.New("whisper: beam size must be 0..10")
	}

	q := url.Values{}
	if opts.Task != "" {
		q.Set("task", opts.Task)
	}
	if opts.Language != "" {
		q.Set("language", opts.Language)
	}
	if opts.BeamSize != 0 {
		q.Set("beam_size", strconv.Itoa(opts.BeamSize))
	}
	if opts.NoWords {
		q.Set("word_timestamps", "false")
	}
	if opts.VAD != nil {
		q.Set("vad_filter", strconv.FormatBool(*opts.VAD))
	}
	if opts.NoGuard {
		q.Set("guard", "false")
	}

	path := "/v1/transcribe"
	if len(q) > 0 {
		path += "?" + q.Encode()
	}

	var out Result
	if err := c.request(ctx, http.MethodPost, path, struct{ io.Reader }{audio}, size, &out); err != nil {
		return nil, err
	}

	return &out, nil
}

// TranscribeFile sends a file.
func (c *Client) TranscribeFile(ctx context.Context, path string, opts Options) (*Result, error) {
	f, size, err := open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	return c.Transcribe(ctx, f, size, opts)
}

// Language detects the language of audio from a reader without
// transcribing it; size -1 means unknown. windows is how many 30 s
// windows to listen to, 0: the default of the service. The caller owns
// the reader.
func (c *Client) Language(ctx context.Context, audio io.Reader, size int64, windows int) (*Language, error) {
	if audio == nil {
		return nil, errors.New("whisper: nil audio reader")
	}
	if windows < 0 || windows > 12 {
		return nil, errors.New("whisper: windows must be 0..12")
	}

	path := "/v1/language"
	if windows != 0 {
		path += "?segments=" + strconv.Itoa(windows)
	}

	var out Language
	if err := c.request(ctx, http.MethodPost, path, struct{ io.Reader }{audio}, size, &out); err != nil {
		return nil, err
	}

	return &out, nil
}

// LanguageFile sends a file.
func (c *Client) LanguageFile(ctx context.Context, path string, windows int) (*Language, error) {
	f, size, err := open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	return c.Language(ctx, f, size, windows)
}

// open is a nonempty regular file and its size.
func open(path string) (*os.File, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}

	info, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, 0, err
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		f.Close()
		return nil, 0, errors.New("whisper: expected a nonempty regular file")
	}

	return f, info.Size(), nil
}

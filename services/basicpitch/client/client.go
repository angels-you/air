// Package basicpitch is a standard-library-only client for the Basic
// Pitch HTTP service (services/basicpitch): notes, MIDI and note
// statistics of a track.
package basicpitch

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
)

// Note is one transcribed note. Times are seconds of the uploaded file.
type Note struct {
	Start     float64 `json:"start"`
	End       float64 `json:"end"`
	Pitch     int     `json:"pitch"`           // MIDI number, 21..108
	Amplitude float64 `json:"amplitude"`       // 0..1 model activation, velocity = round(127*amplitude)
	Bends     []int   `json:"bends,omitempty"` // thirds of a semitone, one per model frame of the note
}

// Key is a key guessed from the transcribed notes only. It is not a
// measured key: Method says how it was made.
type Key struct {
	Key               string  `json:"key"`
	Scale             string  `json:"scale"`
	Correlation       float64 `json:"correlation"`
	SecondKey         string  `json:"second_key"`
	SecondScale       string  `json:"second_scale"`
	SecondCorrelation float64 `json:"second_correlation"`
	Method            string  `json:"method"`
}

// Register is the share of the note time below C3, C3..B4 and from C5.
type Register struct {
	Low  *float64 `json:"low"`
	Mid  *float64 `json:"mid"`
	High *float64 `json:"high"`
}

// Stats are the aggregated values of the notes. A nil field is unknown.
type Stats struct {
	NoteCount           int        `json:"note_count"`
	NotesPerSecond      *float64   `json:"notes_per_second"`
	PitchMinMIDI        *int       `json:"pitch_min_midi"`
	PitchMaxMIDI        *int       `json:"pitch_max_midi"`
	PitchMinNote        *string    `json:"pitch_min_note"`
	PitchMaxNote        *string    `json:"pitch_max_note"`
	PitchRange          *int       `json:"pitch_range_semitones"`
	PitchMean           *float64   `json:"pitch_mean_midi"`
	PitchMedian         *float64   `json:"pitch_median_midi"`
	PitchStd            *float64   `json:"pitch_std_semitones"`
	PitchMeanWeighted   *float64   `json:"pitch_mean_weighted_midi"` // weighted by note duration
	PitchClassHistogram []*float64 `json:"pitch_class_histogram"`    // 12 shares of the note time, C first
	PitchClassTop       []string   `json:"pitch_class_top"`
	RegisterShare       *Register  `json:"register_share"`
	NoteDurationMean    *float64   `json:"note_duration_mean"`   // seconds
	NoteDurationMedian  *float64   `json:"note_duration_median"` // seconds
	AmplitudeMean       *float64   `json:"amplitude_mean"`
	PolyphonyMean       *float64   `json:"polyphony_mean"` // notes sounding together while any note sounds
	PolyphonyMax        *int       `json:"polyphony_max"`
	NoteCoverage        *float64   `json:"note_coverage"`                   // share of the file with a note sounding
	PitchBendShare      *float64   `json:"pitch_bend_share"`                // share of notes whose pitch moves a semitone or more inside the note
	PitchBendRangeMean  *float64   `json:"pitch_bend_range_mean_semitones"` // mean pitch movement inside a note
	KeyEstimate         *Key       `json:"key_estimate"`
}

// Params are the thresholds the notes were made with.
type Params struct {
	OnsetThreshold     float64  `json:"onset_threshold"`
	FrameThreshold     float64  `json:"frame_threshold"`
	MinimumNoteMS      float64  `json:"minimum_note_ms"`
	MinimumFrequency   *float64 `json:"minimum_frequency"`
	MaximumFrequency   *float64 `json:"maximum_frequency"`
	MelodiaTrick       bool     `json:"melodia_trick"`
	MultiplePitchBends bool     `json:"multiple_pitch_bends"`
}

// Result is the answer of POST /v1/transcribe.
type Result struct {
	Model        string   `json:"model"`
	Version      string   `json:"version"` // of the basic-pitch package
	Backend      string   `json:"backend"`
	Runtime      string   `json:"runtime"`
	SampleRate   int      `json:"sample_rate"`
	Duration     float64  `json:"duration"`
	Params       Params   `json:"params"`
	PitchClasses []string `json:"pitch_classes"`
	Stats        Stats    `json:"stats"`
	Notes        []Note   `json:"notes,omitempty"`
	MIDI         []byte   `json:"midi_base64,omitempty"` // a standard MIDI file, absent without notes
	ElapsedMS    int64    `json:"elapsed_ms"`
}

// ModelInfo is the answer of GET /v1/model.
type ModelInfo struct {
	Model           string `json:"model"`
	Version         string `json:"version"`
	Backend         string `json:"backend"`
	Runtime         string `json:"runtime"`
	Device          string `json:"device"`
	SampleRate      int    `json:"sample_rate"`
	PitchMinMIDI    int    `json:"pitch_min_midi"`
	PitchMaxMIDI    int    `json:"pitch_max_midi"`
	MaxUploadBytes  int64  `json:"max_upload_bytes"`
	MaxAudioSeconds int    `json:"max_audio_seconds"`
}

// Options of a transcription. Zero values keep the defaults of the model.
type Options struct {
	OnsetThreshold     float64 // 0.5
	FrameThreshold     float64 // 0.3
	MinimumNoteMS      float64 // 127.7
	MinimumFrequency   float64 // Hz, 0: no limit
	MaximumFrequency   float64 // Hz, 0: no limit
	NoMelodiaTrick     bool
	MultiplePitchBends bool // bends of overlapping notes in the MIDI, one instrument per pitch
	NoNotes            bool // leave the note list out
	Bends              bool // pitch bends of every note in the note list
	NoMIDI             bool // leave the MIDI file out
}

// Client of the service.
type Client struct {
	BaseURL string
	APIKey  string
	HTTP    *http.Client
}

// Error is an error answer of the service.
type Error struct {
	Status  int
	Code    string
	Message string
}

// Error is the text of the error.
func (e *Error) Error() string {
	return fmt.Sprintf("basicpitch: http %d %s: %s", e.Status, e.Code, e.Message)
}

// New is a client of the service at baseURL. Requests have no timeout
// of their own: pass a context with a deadline or set HTTP.Timeout.
func New(baseURL string) *Client {
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), HTTP: &http.Client{}}
}

// do sends the request and decodes the JSON answer into out.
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
		hc = http.DefaultClient
	}

	resp, err := hc.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))

		var e struct {
			Error struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(b, &e) != nil || e.Error.Message == "" {
			e.Error.Message = strings.TrimSpace(string(b))
		}

		return &Error{Status: resp.StatusCode, Code: e.Error.Code, Message: e.Error.Message}
	}

	return json.NewDecoder(io.LimitReader(resp.Body, 256<<20)).Decode(out)
}

// query builds the query of /v1/transcribe.
func (o Options) query() (url.Values, error) {
	q := url.Values{}

	for _, t := range []struct {
		key   string
		value float64
		max   float64
	}{
		{"onset_threshold", o.OnsetThreshold, 1},
		{"frame_threshold", o.FrameThreshold, 1},
		{"minimum_note_ms", o.MinimumNoteMS, 2000},
		{"minimum_frequency", o.MinimumFrequency, 10000},
		{"maximum_frequency", o.MaximumFrequency, 10000},
	} {
		if t.value == 0 {
			continue
		}
		if t.value < 0 || t.value > t.max {
			return nil, fmt.Errorf("basicpitch: %s out of range", t.key)
		}

		q.Set(t.key, strconv.FormatFloat(t.value, 'f', -1, 64))
	}

	q.Set("melodia_trick", strconv.FormatBool(!o.NoMelodiaTrick))
	q.Set("multiple_pitch_bends", strconv.FormatBool(o.MultiplePitchBends))
	q.Set("notes", strconv.FormatBool(!o.NoNotes))
	q.Set("bends", strconv.FormatBool(o.Bends))
	q.Set("midi", strconv.FormatBool(!o.NoMIDI))

	return q, nil
}

// Transcribe streams raw audio of any format ffmpeg reads. size -1 is an unknown length.
func (c *Client) Transcribe(ctx context.Context, r io.Reader, size int64, o Options) (*Result, error) {
	if r == nil || size == 0 || size < -1 {
		return nil, fmt.Errorf("basicpitch: invalid audio reader or size")
	}

	q, err := o.query()
	if err != nil {
		return nil, err
	}

	var result Result
	if err := c.do(ctx, http.MethodPost, "/v1/transcribe?"+q.Encode(), r, size, &result); err != nil {
		return nil, err
	}

	return &result, nil
}

// TranscribeFile uploads the audio file at path.
func (c *Client) TranscribeFile(ctx context.Context, path string, o Options) (*Result, error) {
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
		return nil, fmt.Errorf("basicpitch: not a regular file")
	}

	return c.Transcribe(ctx, f, s.Size(), o)
}

// Ready reports whether the model is loaded.
func (c *Client) Ready(ctx context.Context) error {
	var out struct {
		Status string `json:"status"`
	}
	if err := c.do(ctx, http.MethodGet, "/readyz", nil, 0, &out); err != nil {
		return err
	}
	if out.Status != "ready" {
		return &Error{Status: http.StatusServiceUnavailable, Code: "not_ready", Message: "service is not ready"}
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

// Package demucs is the client of the Demucs separation service
// (services/demucs). Standard library only.
package demucs

import (
	"archive/zip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// DefaultMaxStemBytes caps one unpacked stem when Options.MaxStemBytes is 0:
// 30 minutes of 24 bit stereo at 44.1 kHz with some room.
const DefaultMaxStemBytes = 512 << 20

// maxManifest caps manifest.json.
const maxManifest = 1 << 20

// stemName is what a stem may be called: it becomes a file name.
var stemName = regexp.MustCompile(`^[a-z][a-z0-9_]{0,31}$`)

// Client talks to one demucs service.
type Client struct {
	BaseURL string
	Token   string       // optional bearer token (DEMUCS_API_KEY of the service)
	HTTP    *http.Client // nil: a client without a timeout, the context limits the call
}

// New is a client of the service at baseURL.
func New(baseURL string) *Client {
	return &Client{BaseURL: strings.TrimRight(baseURL, "/")}
}

// Options of one separation. Zero values keep the defaults of the service.
type Options struct {
	Format  string   // wav (default) or flac
	Bits    int      // 16 (default) or 24
	Shifts  *int     // random shifts 0..5, nil: DEMUCS_SHIFTS of the service
	Overlap *float64 // overlap of the model segments 0..0.75, nil: DEMUCS_OVERLAP
	Segment int      // model segment in seconds 2..7, 0: the model default

	MaxStemBytes int64 // cap of one unpacked stem, 0: DefaultMaxStemBytes
}

// Info is the answer of /readyz: the loaded model.
type Info struct {
	Status     string   `json:"status"`
	Model      string   `json:"model"`
	Device     string   `json:"device"`
	Version    string   `json:"version"` // "demucs 4.0.1"
	Torch      string   `json:"torch"`
	Sources    []string `json:"sources"`
	SampleRate int      `json:"sample_rate"`
	Channels   int      `json:"channels"`
}

// Stem is one file of the archive.
type Stem struct {
	Name  string `json:"name"`
	File  string `json:"file"`
	Bytes int64  `json:"bytes"`
}

// Manifest is manifest.json of the archive: the settings and what the
// service measured on the stems. Unknown feature values are null.
type Manifest struct {
	Model             string         `json:"model"`
	Version           string         `json:"version"`
	Torch             string         `json:"torch"`
	Device            string         `json:"device"`
	Format            string         `json:"format"`
	Bits              int            `json:"bits"`
	SampleRate        int            `json:"sample_rate"`
	Channels          int            `json:"channels"`
	DurationSeconds   float64        `json:"duration_seconds"`
	Gain              float64        `json:"gain"` // one gain of all the files, below 1 when a stem would clip
	Shifts            int            `json:"shifts"`
	Overlap           float64        `json:"overlap"`
	Segment           *int           `json:"segment"`
	BlockSeconds      float64        `json:"block_seconds"`
	ProcessingSeconds float64        `json:"processing_seconds"`
	Features          map[string]any `json:"features"`
	Data              map[string]any `json:"data"`
	Stems             []Stem         `json:"stems"`
}

// Result is a separation unpacked into a folder.
type Result struct {
	Manifest
	Files map[string]string `json:"files"` // stem name -> path of its file
}

// APIError is an error answer of the service.
type APIError struct {
	Status     int
	Code       string // invalid_audio, too_short, too_long, too_large, busy, unauthorized, internal...
	Message    string
	RetryAfter string
}

// Error is the text of the error.
func (e *APIError) Error() string {
	return fmt.Sprintf("demucs http %d %s: %s", e.Status, e.Code, e.Message)
}

// do sends one request; a non 200 answer is an *APIError.
func (c *Client) do(ctx context.Context, method, path string, body io.Reader, size int64) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.BaseURL, "/")+path, body)
	if err != nil {
		return nil, err
	}

	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/octet-stream")
		req.Header.Set("Accept", "application/zip")
		req.ContentLength = size
	}

	// never follow a redirect with private audio or the token
	hc := http.Client{}
	if c.HTTP != nil {
		hc = *c.HTTP
	}
	hc.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode != http.StatusOK {
		defer resp.Body.Close()

		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		e := &APIError{Status: resp.StatusCode, RetryAfter: resp.Header.Get("Retry-After")}

		var answer struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		}
		if json.Unmarshal(raw, &answer) == nil && answer.Message != "" {
			e.Code, e.Message = answer.Code, answer.Message
		} else {
			e.Message = strings.TrimSpace(string(raw))
		}

		return nil, e
	}

	return resp, nil
}

// Ready asks /readyz: the service answers only when the model is loaded.
func (c *Client) Ready(ctx context.Context) (*Info, error) {
	resp, err := c.do(ctx, http.MethodGet, "/readyz", nil, 0)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	info := &Info{}
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxManifest)).Decode(info); err != nil {
		return nil, fmt.Errorf("demucs readyz: %w", err)
	}
	if info.Status != "ready" || info.Model == "" {
		return nil, errors.New("demucs readyz: model is not loaded")
	}

	return info, nil
}

// Separate uploads the audio file input and unpacks the stems of the
// answer into dir (created when missing). The archive is downloaded into
// dir and removed; on an error the files written so far are removed too.
func (c *Client) Separate(ctx context.Context, input, dir string, opts Options) (*Result, error) {
	in, err := os.Open(input)
	if err != nil {
		return nil, err
	}
	defer in.Close()

	st, err := in.Stat()
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() || st.Size() == 0 {
		return nil, errors.New("demucs: input must be a non empty regular file")
	}

	limit := opts.MaxStemBytes
	if limit <= 0 {
		limit = DefaultMaxStemBytes
	}

	q := url.Values{}
	if opts.Format != "" {
		q.Set("format", opts.Format)
	}
	if opts.Bits != 0 {
		q.Set("bits", strconv.Itoa(opts.Bits))
	}
	if opts.Shifts != nil {
		q.Set("shifts", strconv.Itoa(*opts.Shifts))
	}
	if opts.Overlap != nil {
		q.Set("overlap", strconv.FormatFloat(*opts.Overlap, 'f', -1, 64))
	}
	if opts.Segment != 0 {
		q.Set("segment", strconv.Itoa(opts.Segment))
	}

	path := "/v1/separate"
	if len(q) > 0 {
		path += "?" + q.Encode()
	}

	resp, err := c.do(ctx, http.MethodPost, path, in, st.Size())
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	kind, _, err := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if err != nil || kind != "application/zip" {
		return nil, fmt.Errorf("demucs: unexpected content type %q", resp.Header.Get("Content-Type"))
	}

	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}

	tmp, err := os.CreateTemp(dir, ".stems-*.zip")
	if err != nil {
		return nil, err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()

	// the whole archive: the stems (stored, not compressed) and the manifest
	total := maxStems*limit + 2*maxManifest
	n, err := io.Copy(tmp, io.LimitReader(resp.Body, total+1))
	if err != nil {
		return nil, fmt.Errorf("demucs: download: %w", err)
	}
	if n > total {
		return nil, fmt.Errorf("demucs: archive is larger than %d bytes", total)
	}
	if resp.ContentLength >= 0 && n != resp.ContentLength {
		return nil, fmt.Errorf("demucs: download: %w", io.ErrUnexpectedEOF)
	}
	if err := tmp.Close(); err != nil {
		return nil, err
	}

	return Unpack(tmp.Name(), dir, limit)
}

// maxStems is the most files an archive may carry.
const maxStems = 8

// Unpack reads manifest.json of the archive and writes the stems it
// lists into dir. Only plain "<name>.<format>" entries of the manifest are
// written, every one checked against its declared size and against limit:
// an entry can neither leave dir nor fill the disk.
func Unpack(archive, dir string, limit int64) (*Result, error) {
	z, err := zip.OpenReader(archive)
	if err != nil {
		return nil, fmt.Errorf("demucs: archive: %w", err)
	}
	defer z.Close()

	entries := map[string]*zip.File{}
	for _, f := range z.File {
		entries[f.Name] = f
	}

	mf := entries["manifest.json"]
	if mf == nil {
		return nil, errors.New("demucs: archive has no manifest.json")
	}
	if mf.UncompressedSize64 > maxManifest {
		return nil, errors.New("demucs: manifest is too large")
	}

	raw, err := readAll(mf, maxManifest)
	if err != nil {
		return nil, fmt.Errorf("demucs: manifest: %w", err)
	}

	res := &Result{Files: map[string]string{}}
	if err := json.Unmarshal(raw, &res.Manifest); err != nil {
		return nil, fmt.Errorf("demucs: manifest: %w", err)
	}

	if len(res.Stems) == 0 || len(res.Stems) > maxStems {
		return nil, fmt.Errorf("demucs: manifest lists %d stems", len(res.Stems))
	}
	if res.Format != "wav" && res.Format != "flac" {
		return nil, fmt.Errorf("demucs: unexpected stem format %q", res.Format)
	}

	done := false
	defer func() {
		if !done {
			for _, p := range res.Files {
				os.Remove(p)
			}
		}
	}()

	for _, stem := range res.Stems {
		// the file name is rebuilt from the checked name, never taken from the archive
		if !stemName.MatchString(stem.Name) || stem.File != stem.Name+"."+res.Format {
			return nil, fmt.Errorf("demucs: unexpected stem %q (%q)", stem.Name, stem.File)
		}
		if _, dup := res.Files[stem.Name]; dup {
			return nil, fmt.Errorf("demucs: stem %q listed twice", stem.Name)
		}

		f := entries[stem.File]
		if f == nil || !f.Mode().IsRegular() {
			return nil, fmt.Errorf("demucs: stem %q is missing in the archive", stem.Name)
		}
		if stem.Bytes <= 0 || f.UncompressedSize64 != uint64(stem.Bytes) {
			return nil, fmt.Errorf("demucs: stem %q has an unexpected size", stem.Name)
		}
		if stem.Bytes > limit {
			return nil, fmt.Errorf("demucs: stem %q is larger than %d bytes", stem.Name, limit)
		}

		target := filepath.Join(dir, stem.Name+"."+res.Format)
		res.Files[stem.Name] = target
		if err := extract(f, target, stem.Bytes); err != nil {
			return nil, fmt.Errorf("demucs: stem %q: %w", stem.Name, err)
		}
	}

	done = true
	return res, nil
}

// readAll reads a small entry of at most limit bytes.
func readAll(f *zip.File, limit int64) ([]byte, error) {
	r, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer r.Close()

	raw, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) > limit {
		return nil, errors.New("too large")
	}

	return raw, nil
}

// extract writes exactly size bytes of the entry to target.
func extract(f *zip.File, target string, size int64) error {
	r, err := f.Open()
	if err != nil {
		return err
	}
	defer r.Close()

	w, err := os.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}

	n, err := io.Copy(w, io.LimitReader(r, size+1))
	if cerr := w.Close(); err == nil {
		err = cerr
	}
	if err == nil && n != size {
		err = fmt.Errorf("wrote %d bytes, want %d", n, size)
	}

	return err
}

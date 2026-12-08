package providers

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/angels-you/air/models"
)

// Settings are the keys every external provider has under its prefix.
type Settings struct {
	Enabled     bool          `env:"ENABLED"`
	APIKey      string        `env:"API_KEY"`
	BaseURL     string        `env:"BASE_URL"`
	Model       string        `env:"MODEL"`
	Timeout     time.Duration `env:"TIMEOUT"`
	RPM         int           `env:"RPM"`
	Concurrency int           `env:"CONCURRENCY"`
	Attempts    int           `env:"ATTEMPTS"`
}

// JSONRequest builds a request with a JSON body for every attempt.
func JSONRequest(method, url string, body any, headers map[string]string) func(ctx context.Context) (*http.Request, error) {
	var data []byte
	var merr error
	if body != nil {
		data, merr = json.Marshal(body)
	}

	return func(ctx context.Context) (*http.Request, error) {
		if merr != nil {
			return nil, models.NewError(models.CodeInternal, "cannot encode the request", false, merr)
		}

		var r io.Reader
		if data != nil {
			r = bytes.NewReader(data)
		}

		req, err := http.NewRequestWithContext(ctx, method, url, r)
		if err != nil {
			return nil, models.NewError(models.CodeInternal, "cannot build the request", false, err)
		}

		if data != nil {
			req.Header.Set("Content-Type", "application/json")
		}
		req.Header.Set("Accept", "application/json")

		for k, v := range headers {
			req.Header.Set(k, v)
		}

		return req, nil
	}
}

// Form is a multipart body with fields and one file, streamed from disk
// for every attempt. The request has a Content-Length: some APIs (ACRCloud)
// refuse a chunked body.
type Form struct {
	Fields    [][2]string
	FileField string
	FileName  string
	FilePath  string
	FileMIME  string
}

// body is the form of one attempt: head, the file, the closing boundary.
type body struct {
	io.Reader
	file *os.File
}

// Close the file.
func (a body) Close() error { return a.file.Close() }

// Request builds the multipart request for every attempt.
func (a *Form) Request(url string, headers map[string]string) func(ctx context.Context) (*http.Request, error) {
	return func(ctx context.Context) (*http.Request, error) {
		f, err := os.Open(a.FilePath)
		if err != nil {
			return nil, models.NewError(models.CodeInternal, "cannot open the audio", false, err)
		}

		st, err := f.Stat()
		if err != nil {
			f.Close()
			return nil, models.NewError(models.CodeInternal, "cannot open the audio", false, err)
		}

		// everything before the bytes of the file
		var head bytes.Buffer
		mw := multipart.NewWriter(&head)

		for _, kv := range a.Fields {
			if err == nil {
				err = mw.WriteField(kv[0], kv[1])
			}
		}

		h := make(textproto.MIMEHeader)
		h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="%s"; filename="%s"`, a.FileField, filepath.Base(a.FileName)))
		h.Set("Content-Type", a.FileMIME)

		if err == nil {
			_, err = mw.CreatePart(h)
		}

		if err != nil {
			f.Close()
			return nil, models.NewError(models.CodeInternal, "cannot build the request", false, err)
		}

		// what multipart.Writer.Close writes
		tail := "\r\n--" + mw.Boundary() + "--\r\n"
		length := int64(head.Len()) + st.Size() + int64(len(tail))

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, body{io.MultiReader(&head, f, strings.NewReader(tail)), f})
		if err != nil {
			f.Close()
			return nil, models.NewError(models.CodeInternal, "cannot build the request", false, err)
		}

		req.ContentLength = length
		req.Header.Set("Content-Type", mw.FormDataContentType())
		req.Header.Set("Accept", "application/json")
		for k, v := range headers {
			req.Header.Set(k, v)
		}

		return req, nil
	}
}

// Decode reads a JSON answer.
func Decode(body []byte, v any) *models.ProviderError {
	err := json.Unmarshal(body, v)
	if err != nil {
		return models.NewError(models.CodeBadResponse, "the answer is not valid json", false, err)
	}

	return nil
}

// Hash is the sha256 of s, hex.
func Hash(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

// Cut keeps a message short.
func Cut(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) > n {
		return s[:n]
	}

	return s
}

// Float is v as a pointer, nil for NaN and Inf.
func Float(v float64) *float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}

	return &v
}

// Unit is a 0..1 value, clamped; nil stays nil.
func Unit(v *float64) *float64 {
	if v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
		return nil
	}

	x := math.Max(0, math.Min(1, *v))
	return &x
}

// Seconds of audio as a pointer.
func Seconds(v float64) *float64 {
	if v <= 0 {
		return nil
	}

	v = math.Round(v*1000) / 1000
	return &v
}

// Str is s as a pointer, nil when empty.
func Str(s string) *string {
	if s == "" {
		return nil
	}

	return &s
}

// Bool is b as a pointer.
func Bool(b bool) *bool {
	return &b
}

// Sanitize copies vendor data for the published Data map: depth 4,
// strings cut to 500, lists to 100, keys that may hold secrets or
// addresses dropped, url values dropped.
func Sanitize(in map[string]any) map[string]any {
	s := sanitizer{blocked: []string{"url", "key", "token", "secret", "signature", "password", "email", "auth", "path"}}

	out, _ := s.value(in, 0).(map[string]any)
	if len(out) == 0 {
		return nil
	}

	return out
}

// sanitizer is the state of Sanitize.
type sanitizer struct {
	blocked []string
}

// value copies one value; nil drops it.
func (a *sanitizer) value(v any, depth int) any {
	if depth > 4 {
		return nil
	}

	switch x := v.(type) {
	case map[string]any:
		out := map[string]any{}
		for k, item := range x {
			if a.secret(k) {
				continue
			}

			if c := a.value(item, depth+1); c != nil {
				out[k] = c
			}
		}
		return out
	case []any:
		n := min(len(x), 100)
		out := make([]any, 0, n)
		for _, item := range x[:n] {
			out = append(out, a.value(item, depth+1))
		}
		return out
	case string:
		low := strings.ToLower(x)
		switch {
		case strings.HasPrefix(low, "http://"), strings.HasPrefix(low, "https://"), strings.HasPrefix(low, "/tmp/"):
			return nil
		case len(x) > 500:
			return x[:500]
		}
		return x
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil
		}
	}

	return v
}

// secret reports a key that may hold a secret or an address.
func (a *sanitizer) secret(key string) bool {
	low := strings.ToLower(key)
	for _, b := range a.blocked {
		if strings.Contains(low, b) {
			return true
		}
	}

	return false
}

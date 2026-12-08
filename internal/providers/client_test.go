package providers

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/angels-you/air/internal/security"
	"github.com/angels-you/air/models"
)

// scripted answers the statuses in order, then 200.
func scripted(t *testing.T, statuses []int, header map[string]string) (*httptest.Server, *atomic.Int32) {
	var n atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		i := int(n.Add(1)) - 1
		if i < len(statuses) {
			for k, v := range header {
				w.Header().Set(k, v)
			}
			w.WriteHeader(statuses[i])
			w.Write([]byte(`{"error":"x"}`))
			return
		}
		w.Write([]byte(`{"ok":true}`))
	}))
	t.Cleanup(srv.Close)
	return srv, &n
}

func testClient(attempts int) *Client {
	c := NewClient("test", attempts, false, true)
	c.Backoff = time.Millisecond
	c.MaxDelay = 20 * time.Millisecond
	return c
}

type obs struct {
	mu       sync.Mutex
	statuses []int
	retried  int
}

func (a *obs) Request(p string, status int) {
	a.mu.Lock()
	a.statuses = append(a.statuses, status)
	a.mu.Unlock()
}
func (a *obs) Retried(p string) { a.mu.Lock(); a.retried++; a.mu.Unlock() }

func TestClientRetriesSafe(t *testing.T) {
	srv, n := scripted(t, []int{500, 429, 503}, nil)
	c := testClient(4)
	o := &obs{}
	c.Observer = o

	resp, err := c.Do(context.Background(), Call{Build: JSONRequest("GET", srv.URL, nil, nil), Safe: true})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Attempts != 4 || n.Load() != 4 || string(resp.Body) != `{"ok":true}` {
		t.Errorf("attempts %d requests %d", resp.Attempts, n.Load())
	}
	if o.retried != 3 || len(o.statuses) != 4 {
		t.Errorf("observer = %+v", o)
	}
}

func TestClientGivesUp(t *testing.T) {
	srv, n := scripted(t, []int{503, 503, 503, 503}, nil)
	_, err := testClient(3).Do(context.Background(), Call{Build: JSONRequest("GET", srv.URL, nil, nil), Safe: true})
	if err == nil || err.Code != models.CodeProviderUnavailable || n.Load() != 3 {
		t.Errorf("err %v after %d requests", err, n.Load())
	}
}

func TestClientUnsafeAmbiguous(t *testing.T) {
	for _, status := range []int{500, 504} {
		srv, n := scripted(t, []int{status, status}, nil)
		_, err := testClient(3).Do(context.Background(), Call{Build: JSONRequest("POST", srv.URL, map[string]string{"a": "b"}, nil)})
		if err == nil || err.Code != models.CodeAmbiguousRequest || err.Retryable {
			t.Errorf("%d: %v", status, err)
		}
		if n.Load() != 1 {
			t.Errorf("%d: unsafe call sent %d times", status, n.Load())
		}
	}

	// a 429 or 503 was refused before any work: retried even when unsafe
	srv, n := scripted(t, []int{429, 503}, nil)
	_, err := testClient(3).Do(context.Background(), Call{Build: JSONRequest("POST", srv.URL, nil, nil)})
	if err != nil || n.Load() != 3 {
		t.Errorf("429/503 unsafe: %v after %d", err, n.Load())
	}
}

func TestClientNoRetry(t *testing.T) {
	cases := map[int]string{
		401: models.CodeInvalidCredentials,
		402: models.CodeInsufficientCredits,
		403: models.CodeForbidden,
		404: models.CodeProviderError,
		413: models.CodeFileTooLarge,
		415: models.CodeUnsupportedFormat,
	}
	for status, code := range cases {
		srv, n := scripted(t, []int{status}, nil)
		_, err := testClient(3).Do(context.Background(), Call{Build: JSONRequest("GET", srv.URL, nil, nil), Safe: true})
		if err == nil || err.Code != code || n.Load() != 1 {
			t.Errorf("%d: %v after %d", status, err, n.Load())
		}
	}

	// a custom classifier
	srv, _ := scripted(t, []int{400}, nil)
	_, err := testClient(1).Do(context.Background(), Call{
		Build: JSONRequest("GET", srv.URL, nil, nil),
		Classify: func(status int, body []byte) *models.ProviderError {
			return models.NewError(models.CodeRefusal, string(body), false, nil)
		},
	})
	if err == nil || err.Code != models.CodeRefusal || !strings.Contains(err.Message, "error") {
		t.Errorf("classify: %v", err)
	}
}

func TestClientRetryAfter(t *testing.T) {
	srv, n := scripted(t, []int{429}, map[string]string{"Retry-After": "1"})
	c := testClient(2)
	c.MaxDelay = 300 * time.Millisecond // caps the 1 s Retry-After

	started := time.Now()
	_, err := c.Do(context.Background(), Call{Build: JSONRequest("GET", srv.URL, nil, nil), Safe: true})
	elapsed := time.Since(started)
	if err != nil || n.Load() != 2 {
		t.Fatalf("%v after %d", err, n.Load())
	}
	if elapsed < 250*time.Millisecond || elapsed > 900*time.Millisecond {
		t.Errorf("Retry-After not honoured (capped at MaxDelay): %v", elapsed)
	}

	// a deadline shorter than Retry-After: no wait, the last error
	srv2, _ := scripted(t, []int{429, 429}, map[string]string{"Retry-After": "10"})
	c2 := testClient(3)
	c2.MaxDelay = 10 * time.Second
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	started = time.Now()
	_, err = c2.Do(ctx, Call{Build: JSONRequest("GET", srv2.URL, nil, nil), Safe: true})
	if err == nil || err.Code != models.CodeRateLimited || time.Since(started) > time.Second {
		t.Errorf("deadline before Retry-After: %v %v", err, time.Since(started))
	}
}

func TestRetryAfterParse(t *testing.T) {
	c := &Client{MaxDelay: 30 * time.Second}
	if c.RetryAfter("") != 0 || c.RetryAfter("soon") != 0 {
		t.Error("empty or invalid")
	}
	if c.RetryAfter("5") != 5*time.Second {
		t.Error("seconds")
	}
	if c.RetryAfter("3600") != 30*time.Second {
		t.Error("capped at MaxDelay")
	}
	if c.RetryAfter("-3") != 0 {
		t.Error("negative")
	}
	d := c.RetryAfter(time.Now().Add(10 * time.Second).UTC().Format(http.TimeFormat))
	if d < 8*time.Second || d > 11*time.Second {
		t.Errorf("http date = %v", d)
	}
	if c.RetryAfter(time.Now().Add(-time.Hour).UTC().Format(http.TimeFormat)) != 0 {
		t.Error("past date")
	}
}

func TestBackoff(t *testing.T) {
	c := &Client{Backoff: 100 * time.Millisecond, MaxDelay: time.Second}
	for n := 1; n <= 8; n++ {
		full := time.Duration(math.Min(float64(100*time.Millisecond)*math.Pow(2, float64(n-1)), float64(time.Second)))
		for i := 0; i < 50; i++ {
			d := c.backoff(n)
			if d < full/2 || d > full {
				t.Fatalf("backoff(%d) = %v, want in [%v, %v]", n, d, full/2, full)
			}
		}
	}
}

func TestClientTransportErrors(t *testing.T) {
	// nothing listens: never sent, retried even when unsafe
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close()

	c := testClient(2)
	o := &obs{}
	c.Observer = o
	_, err := c.Do(context.Background(), Call{Build: JSONRequest("POST", url, nil, nil)})
	if err == nil || err.Code != models.CodeProviderUnavailable || !err.Retryable || o.retried != 1 {
		t.Errorf("dial failure: %v retried %d", err, o.retried)
	}

	// the connection dies after the request was sent
	hang := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, _, _ := w.(http.Hijacker).Hijack()
		conn.Close()
	}))
	defer hang.Close()

	var calls atomic.Int32
	build := func(ctx context.Context) (*http.Request, error) {
		calls.Add(1)
		return http.NewRequestWithContext(ctx, "POST", hang.URL, strings.NewReader("x"))
	}
	_, err = testClient(3).Do(context.Background(), Call{Build: build})
	if err == nil || err.Code != models.CodeAmbiguousRequest || calls.Load() != 1 {
		t.Errorf("unsafe broken connection: %v after %d", err, calls.Load())
	}

	calls.Store(0)
	_, err = testClient(3).Do(context.Background(), Call{Build: build, Safe: true})
	if err == nil || err.Code != models.CodeProviderUnavailable || calls.Load() != 3 {
		t.Errorf("safe broken connection: %v after %d", err, calls.Load())
	}

	// unsafe call timing out after it was sent
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer slow.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_, err = testClient(3).Do(ctx, Call{Build: JSONRequest("POST", slow.URL, nil, nil)})
	if err == nil || err.Code != models.CodeAmbiguousRequest {
		t.Errorf("unsafe timeout: %v", err)
	}
	ctx2, cancel2 := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel2()
	_, err = testClient(3).Do(ctx2, Call{Build: JSONRequest("GET", slow.URL, nil, nil), Safe: true})
	if err == nil || err.Code != models.CodeTimeout {
		t.Errorf("safe timeout: %v", err)
	}
}

func TestNewClientAddressRules(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("{}")) }))
	defer srv.Close()

	api := NewClient("api", 1, false, false)
	_, err := api.Do(context.Background(), Call{Build: JSONRequest("GET", srv.URL, nil, nil), Safe: true})
	if err == nil || !errors.Is(err, security.ErrPrivateAddress) {
		t.Errorf("api client reached a private address: %v", err)
	}

	local := NewClient("local", 1, true, false)
	if _, err := local.Do(context.Background(), Call{Build: JSONRequest("GET", srv.URL, nil, nil), Safe: true}); err != nil {
		t.Errorf("local client on loopback: %v", err)
	}

	// local workers never follow redirects
	redir := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, srv.URL, http.StatusFound)
	}))
	defer redir.Close()
	if _, err := local.Do(context.Background(), Call{Build: JSONRequest("GET", redir.URL, nil, nil), Safe: true}); err == nil {
		t.Error("local client followed a redirect")
	}
}

func TestLimiter(t *testing.T) {
	l := &Limiter{Concurrent: 2}
	var active, peak atomic.Int32
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			release, err := l.Acquire(context.Background())
			if err != nil {
				t.Error(err)
				return
			}
			n := active.Add(1)
			for {
				p := peak.Load()
				if n <= p || peak.CompareAndSwap(p, n) {
					break
				}
			}
			time.Sleep(10 * time.Millisecond)
			active.Add(-1)
			release()
		}()
	}
	wg.Wait()
	if peak.Load() > 2 {
		t.Errorf("Concurrent 2: peak %d", peak.Load())
	}

	rate := &Limiter{PerMinute: 600} // one every 100 ms
	started := time.Now()
	for i := 0; i < 3; i++ {
		release, _ := rate.Acquire(context.Background())
		release()
	}
	if e := time.Since(started); e < 180*time.Millisecond {
		t.Errorf("PerMinute not spaced: %v", e)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	slow := &Limiter{PerMinute: 1}
	slow.Acquire(context.Background())
	if _, err := slow.Acquire(ctx); err == nil {
		t.Error("cancelled Acquire")
	}

	var nilLimiter *Limiter
	if _, err := nilLimiter.Acquire(context.Background()); err != nil {
		t.Error("nil limiter")
	}
}

func TestFormRequest(t *testing.T) {
	path := filepath.Join(t.TempDir(), "a.wav")
	os.WriteFile(path, []byte("RIFFdata"), 0o600)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// a length, not a chunked body: ACRCloud answers 3002 to chunks
		if r.ContentLength <= 0 || len(r.TransferEncoding) > 0 {
			w.WriteHeader(411)
			return
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			w.WriteHeader(400)
			return
		}
		f, h, err := r.FormFile("file")
		if err != nil || r.FormValue("model") != "m" || h.Filename != "a.wav" || r.Header.Get("X-Key") != "k" {
			w.WriteHeader(400)
			return
		}
		defer f.Close()
		if b, _ := io.ReadAll(f); string(b) != "RIFFdata" || h.Header.Get("Content-Type") != "audio/wav" {
			w.WriteHeader(400)
			return
		}
		w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	form := &Form{Fields: [][2]string{{"model", "m"}}, FileField: "file", FileName: "/some/dir/a.wav", FilePath: path, FileMIME: "audio/wav"}
	resp, err := testClient(2).Do(context.Background(), Call{Build: form.Request(srv.URL, map[string]string{"X-Key": "k"}), Safe: true})
	if err != nil || resp.Status != 200 {
		t.Errorf("form: %v", err)
	}
}

func TestHelpers(t *testing.T) {
	in := map[string]any{
		"genre":     "pop",
		"api_key":   "sk-1",
		"AuthToken": "x",
		"file_path": "/tmp/job/a.wav",
		"link":      "https://cdn.example.com/a?sig=1",
		"tmp":       "/tmp/reporter/job-1/original.flac",
		"long":      strings.Repeat("a", 600),
		"nan":       math.NaN(),
		"list":      []any{"https://x", 1.0, "ok"},
		"deep":      map[string]any{"a": map[string]any{"b": map[string]any{"c": map[string]any{"d": map[string]any{"e": 1}}}}},
	}
	out := Sanitize(in)

	for _, k := range []string{"api_key", "AuthToken", "file_path", "link", "tmp", "nan"} {
		if _, ok := out[k]; ok {
			t.Errorf("Sanitize kept %s", k)
		}
	}
	if out["genre"] != "pop" || len(out["long"].(string)) != 500 {
		t.Errorf("Sanitize = %v", out)
	}
	if l := out["list"].([]any); l[0] != nil || l[2] != "ok" {
		t.Errorf("list = %v", l)
	}
	d := out["deep"].(map[string]any)["a"].(map[string]any)["b"].(map[string]any)["c"].(map[string]any)
	if _, ok := d["d"]; ok {
		if len(d["d"].(map[string]any)) != 0 {
			t.Errorf("depth limit: %v", d)
		}
	}
	if Sanitize(map[string]any{"token": "x"}) != nil {
		t.Error("empty result must be nil")
	}

	if Float(math.NaN()) != nil || Float(math.Inf(1)) != nil || *Float(2) != 2 {
		t.Error("Float")
	}
	if Unit(nil) != nil || *Unit(pf(1.5)) != 1 || *Unit(pf(-1)) != 0 || Unit(pf(math.NaN())) != nil {
		t.Error("Unit")
	}
	if Seconds(0) != nil || *Seconds(1.23456) != 1.235 {
		t.Error("Seconds")
	}
	if Str("") != nil || *Str("a") != "a" || !*Bool(true) {
		t.Error("Str/Bool")
	}
	if Cut("  abcdef ", 3) != "abc" || Hash("") != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" {
		t.Error("Cut/Hash")
	}
	var v map[string]any
	if Decode([]byte("{bad"), &v) == nil || Decode([]byte(`{"a":1}`), &v) != nil {
		t.Error("Decode")
	}
}

func TestPendingIsUnavailable(t *testing.T) {
	for _, p := range []*Pending{
		NewCyanite(PendingConfig{Enabled: true}), NewBridge(PendingConfig{Enabled: true}), NewMusiMap(PendingConfig{}),
		NewAIMS(PendingConfig{}), NewMusicAtlas(PendingConfig{}), NewTrackTag(PendingConfig{}),
	} {
		r, err := p.Analyze(context.Background(), request())
		if err != nil || r.Status != models.StatusUnavailable || r.Error.Code != models.CodeNotImplemented {
			t.Errorf("%s: %+v %v", p.Name(), r, err)
		}
		if p.Check() == nil || p.Info().Verified || !p.Info().SendsAudio || len(p.Capabilities()) == 0 {
			t.Errorf("%s: pending must be unverified and fail Check", p.Name())
		}
	}
}

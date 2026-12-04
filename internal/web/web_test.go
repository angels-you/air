package web_test

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/angels-you/air/internal/downloader"
	"github.com/angels-you/air/internal/web"
	"github.com/angels-you/air/models"
)

// fake is a pipeline that reports 120 BPM pop after a short wait.
type fake struct {
	calls   atomic.Int32
	seen    atomic.Value // the path it got
	profile atomic.Value // the profile of the job
	wait    time.Duration
}

func (a *fake) ProcessFile(ctx context.Context, j *models.Job, path string, info downloader.Info, progress func(models.Progress)) *models.Result {
	a.calls.Add(1)
	a.seen.Store(path)
	a.profile.Store(j.Options.Profile)

	data, _ := os.ReadFile(path)
	progress(models.Progress{Stage: "analyzing", Progress: 40, ProvidersTotal: 2, ProvidersComplete: 1})

	select {
	case <-time.After(a.wait):
	case <-ctx.Done():
		return &models.Result{JobID: j.JobID, Status: models.StatusFailed, Errors: []*models.ProviderError{models.NewError(models.CodeCancelled, "cancelled", false, nil)}}
	}

	bpm, lufs, dur := 120.0, -9.5, 3.0
	key, scale := "A", "minor"

	return &models.Result{
		JobID:     j.JobID,
		Status:    models.StatusComplete,
		Kind:      "music_report",
		Technical: &models.Technical{Duration: &dur, Size: int64(len(data)), SHA256: info.SHA256, Loudness: &models.Loudness{IntegratedLUFS: &lufs}},
		Music:     &models.Music{BPM: &bpm, Key: &key, Scale: &scale},
		Summary:   &models.Summary{Genres: models.SummaryGenres{Primary: "pop"}, Moods: []string{"dreamy", "romantic", "nostalgic", "calm"}},
	}
}

// bench is a page over a fake pipeline.
type bench struct {
	t      *testing.T
	srv    *httptest.Server
	page   *web.Server
	fake   *fake
	temp   string
	cookie *http.Cookie
}

func newBench(t *testing.T, pass string) *bench {
	b := &bench{t: t, fake: &fake{wait: 50 * time.Millisecond}, temp: t.TempDir()}
	b.page = &web.Server{Pipeline: b.fake, TempDir: b.temp, MaxSize: 1 << 20, Pass: pass, Jobs: 1, JobTimeout: 5 * time.Second}
	b.srv = httptest.NewServer(b.page.Handler())
	t.Cleanup(b.srv.Close)

	return b
}

// do sends a request with the page header and the session.
func (b *bench) do(method, path string, body io.Reader, contentType string) (*http.Response, map[string]any) {
	req, _ := http.NewRequest(method, b.srv.URL+path, body)
	req.Header.Set("X-AIR-Request", "1")
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if b.cookie != nil {
		req.AddCookie(b.cookie)
	}

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		b.t.Fatal(err)
	}
	defer resp.Body.Close()

	var out map[string]any
	json.NewDecoder(resp.Body).Decode(&out)

	for _, c := range resp.Cookies() {
		if c.Name == "air_session" {
			b.cookie = c
		}
	}

	return resp, out
}

// upload sends data as a file.
func (b *bench) upload(name string, data []byte) (*http.Response, map[string]any) {
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	f, _ := w.CreateFormFile("file", name)
	f.Write(data)
	w.Close()

	return b.do("POST", "/api/checks", &buf, w.FormDataContentType())
}

// wait polls a check until it ends.
func (b *bench) wait(id string) map[string]any {
	for range 100 {
		_, out := b.do("GET", "/api/checks/"+id, nil, "")
		if out["finished"] == true {
			return out
		}
		time.Sleep(20 * time.Millisecond)
	}

	b.t.Fatal("the check did not end")
	return nil
}

// empty reports whether no upload folder is left.
func (b *bench) empty() bool {
	entries, _ := os.ReadDir(b.temp)
	return len(entries) == 0
}

// TestCheck: upload, progress, summary, result, cleanup.
func TestCheck(t *testing.T) {
	b := newBench(t, "")

	resp, out := b.upload("../../etc/song.mp3", []byte("ID3 fake audio"))
	if resp.StatusCode != 200 || out["id"] == "" {
		t.Fatalf("%d %v", resp.StatusCode, out)
	}

	check := b.wait(out["id"].(string))
	summary := check["summary"].(map[string]any)

	switch {
	case summary["bpm"] != 120.0 || summary["genre"] != "pop" || summary["key"] != "A minor" || summary["lufs"] != -9.5:
		t.Fatalf("summary %v", summary)
	case len(summary["moods"].([]any)) != 3 || summary["status"] != "complete":
		t.Fatalf("summary %v", summary)
	case check["name"] != "song.mp3":
		t.Fatalf("name %v", check["name"])
	case check["result"] == nil || check["progress"] != 100.0:
		t.Fatal("result and progress")
	case !strings.HasPrefix(b.fake.seen.Load().(string), b.temp):
		t.Fatal("the upload is inside TEMP_DIR")
	}

	time.Sleep(20 * time.Millisecond)
	if !b.empty() {
		t.Fatal("the upload folder was left")
	}
}

// TestSameFile: the same bytes again reuse the result: no second job.
func TestSameFile(t *testing.T) {
	b := newBench(t, "")

	_, out := b.upload("a.mp3", []byte("same bytes"))
	b.wait(out["id"].(string))

	_, out = b.upload("b.mp3", []byte("same bytes"))
	check := b.wait(out["id"].(string))

	if b.fake.calls.Load() != 1 || check["cached"] != true || check["name"] != "b.mp3" {
		t.Fatalf("calls %d %v", b.fake.calls.Load(), check["cached"])
	}
}

// TestPassword: the api needs the session; wrong passwords are throttled.
func TestPassword(t *testing.T) {
	b := newBench(t, "12345")

	resp, _ := b.upload("a.mp3", []byte("x"))
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("no session: %d", resp.StatusCode)
	}

	_, s := b.do("GET", "/api/session", nil, "")
	if s["auth"] != true || s["ok"] != false {
		t.Fatalf("session %v", s)
	}

	resp, _ = b.do("POST", "/api/login", strings.NewReader(`{"password":"wrong"}`), "application/json")
	if resp.StatusCode != http.StatusUnauthorized || b.cookie != nil {
		t.Fatalf("wrong password: %d", resp.StatusCode)
	}

	resp, _ = b.do("POST", "/api/login", strings.NewReader(`{"password":"12345"}`), "application/json")
	if resp.StatusCode != 200 || b.cookie == nil || !b.cookie.HttpOnly || b.cookie.SameSite != http.SameSiteStrictMode {
		t.Fatalf("login: %d %+v", resp.StatusCode, b.cookie)
	}

	resp, _ = b.upload("a.mp3", []byte("x"))
	if resp.StatusCode != 200 {
		t.Fatalf("with session: %d", resp.StatusCode)
	}

	// a forged cookie
	b.cookie = &http.Cookie{Name: "air_session", Value: "9999999999.00"}
	resp, _ = b.do("GET", "/api/checks", nil, "")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatal("a forged cookie passed")
	}
}

// TestThrottle: five wrong passwords block the address.
func TestThrottle(t *testing.T) {
	if testing.Short() {
		t.Skip("slow: every wrong password waits")
	}

	b := newBench(t, "12345")
	for range 5 {
		b.do("POST", "/api/login", strings.NewReader(`{"password":"x"}`), "application/json")
	}

	resp, _ := b.do("POST", "/api/login", strings.NewReader(`{"password":"12345"}`), "application/json")
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("not throttled: %d", resp.StatusCode)
	}
}

// TestCSRF: a change without the page header is refused.
func TestCSRF(t *testing.T) {
	b := newBench(t, "")

	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	f, _ := w.CreateFormFile("file", "a.mp3")
	f.Write([]byte("x"))
	w.Close()

	resp, err := http.Post(b.srv.URL+"/api/checks", w.FormDataContentType(), &buf)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	if resp.StatusCode != http.StatusForbidden || b.fake.calls.Load() != 0 {
		t.Fatalf("%d", resp.StatusCode)
	}
}

// TestTooLarge: a file over MAX_FILE_SIZE is refused and removed.
func TestTooLarge(t *testing.T) {
	b := newBench(t, "")

	resp, out := b.upload("big.wav", bytes.Repeat([]byte("x"), 2<<20))
	if resp.StatusCode != http.StatusRequestEntityTooLarge || out["error"] != models.CodeFileTooLarge {
		t.Fatalf("%d %v", resp.StatusCode, out)
	}

	if !b.empty() || b.fake.calls.Load() != 0 {
		t.Fatal("the upload was kept or checked")
	}
}

// TestCancel: a running check stops and its upload is removed.
func TestCancel(t *testing.T) {
	b := newBench(t, "")
	b.fake.wait = 10 * time.Second

	_, out := b.upload("a.mp3", []byte("slow"))
	id := out["id"].(string)

	time.Sleep(50 * time.Millisecond)
	b.do("DELETE", "/api/checks/"+id, nil, "")

	check := b.wait(id)
	if check["stage"] != "cancelled" {
		t.Fatalf("stage %v", check["stage"])
	}

	time.Sleep(20 * time.Millisecond)
	if !b.empty() {
		t.Fatal("the upload folder was left")
	}
}

// TestPage: the page is served with a strict policy.
func TestPage(t *testing.T) {
	b := newBench(t, "")

	for _, path := range []string{"/", "/app.js", "/app.css"} {
		resp, err := http.Get(b.srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()

		csp := resp.Header.Get("Content-Security-Policy")
		if resp.StatusCode != 200 || !strings.Contains(csp, "script-src 'self'") || resp.Header.Get("X-Frame-Options") != "DENY" {
			t.Fatalf("%s: %d %s", path, resp.StatusCode, csp)
		}
	}
}

// TestServeStops: the server ends with its context and waits for checks.
func TestServeStops(t *testing.T) {
	page := &web.Server{Pipeline: &fake{wait: time.Second}, TempDir: t.TempDir(), MaxSize: 1 << 20, Jobs: 1, JobTimeout: time.Minute}

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error)
	go func() { done <- page.Serve(ctx, lis) }()

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Serve did not stop")
	}

}

// TestProfile: the profile field reaches the job and splits the reuse.
func TestProfile(t *testing.T) {
	b := newBench(t, "")

	send := func(profile string) map[string]any {
		var buf bytes.Buffer
		w := multipart.NewWriter(&buf)
		if profile != "" {
			w.WriteField("profile", profile)
		}
		f, _ := w.CreateFormFile("file", "a.mp3")
		f.Write([]byte("bytes"))
		w.Close()

		resp, out := b.do("POST", "/api/checks", &buf, w.FormDataContentType())
		if resp.StatusCode != 200 {
			t.Fatalf("%d %v", resp.StatusCode, out)
		}
		return b.wait(out["id"].(string))
	}

	send("technical")
	if b.fake.profile.Load() != "technical" {
		t.Fatalf("profile %v", b.fake.profile.Load())
	}

	check := send("full")
	if b.fake.calls.Load() != 2 || check["cached"] == true {
		t.Fatal("another profile reused the report")
	}

	check = send("full")
	if b.fake.calls.Load() != 2 || check["cached"] != true {
		t.Fatal("the same profile did not reuse the report")
	}

	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	w.WriteField("profile", "../x")
	f, _ := w.CreateFormFile("file", "a.mp3")
	f.Write([]byte("bytes"))
	w.Close()
	resp, _ := b.do("POST", "/api/checks", &buf, w.FormDataContentType())
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("a bad profile: %d", resp.StatusCode)
	}
}

// TestInfo: the instance info needs the session.
func TestInfo(t *testing.T) {
	b := newBench(t, "12345")
	b.page.Info = func() web.Info { return web.Info{Env: "development", Profiles: []string{"standard"}} }

	resp, _ := b.do("GET", "/api/info", nil, "")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("no session: %d", resp.StatusCode)
	}

	b.do("POST", "/api/login", strings.NewReader(`{"password":"12345"}`), "application/json")
	resp, out := b.do("GET", "/api/info", nil, "")
	if resp.StatusCode != 200 || out["env"] != "development" {
		t.Fatalf("%d %v", resp.StatusCode, out)
	}
}

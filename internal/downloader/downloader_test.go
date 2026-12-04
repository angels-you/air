package downloader

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/hex"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/angels-you/air/internal/security"
	"github.com/angels-you/air/models"
)

func code(err error) string {
	var e *models.ProviderError
	if errors.As(err, &e) {
		return e.Code
	}
	return ""
}

func noFile(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("file left behind: %s (%v)", path, err)
	}
}

func TestCheckSchemes(t *testing.T) {
	d := &Downloader{}

	refused := []string{
		"file:///etc/passwd",
		"ftp://storage.example.com/song.flac",
		"gopher://storage.example.com/x",
		"http://storage.example.com/song.flac",
		"https://user:pw@storage.example.com/song.flac",
		"https://127.0.0.1/song.flac",
		"https://10.0.0.1/song.flac",
		"https://169.254.169.254/latest/meta-data",
		"https://[::1]/song.flac",
		"https:///nohost",
	}
	for _, raw := range refused {
		u, err := url.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		if c := code(d.Check(u)); c != models.CodeSourceNotAllowed {
			t.Errorf("%s: code %q, want source_not_allowed", raw, c)
		}
	}

	ok, _ := url.Parse("https://storage.example.com/song.flac?X-Amz-Signature=x")
	if err := d.Check(ok); err != nil {
		t.Errorf("https public host: %v", err)
	}

	dev := &Downloader{AllowInsecure: true}
	for _, raw := range []string{"http://127.0.0.1:9000/a.flac", "https://10.0.0.1/a.flac"} {
		u, _ := url.Parse(raw)
		if err := dev.Check(u); err != nil {
			t.Errorf("AllowInsecure %s: %v", raw, err)
		}
	}
	for _, raw := range []string{"file:///etc/passwd", "ftp://h/x"} {
		u, _ := url.Parse(raw)
		if dev.Check(u) == nil {
			t.Errorf("AllowInsecure must still refuse %s", raw)
		}
	}
}

func TestCheckAllowedHosts(t *testing.T) {
	d := &Downloader{AllowedHosts: []string{"storage.example.com", "cdn.example.org"}}

	cases := map[string]bool{
		"https://storage.example.com/a":        true,
		"https://eu.storage.example.com/a":     true,
		"https://x.cdn.example.org/a":          true,
		"https://example.com/a":                false,
		"https://storage.example.com.evil/a":   false,
		"https://evil.com/storage.example.com": false,
	}

	for raw, want := range cases {
		u, _ := url.Parse(raw)
		err := d.Check(u)
		if want && err != nil {
			t.Errorf("%s refused: %v", raw, err)
		}
		if !want && code(err) != models.CodeSourceNotAllowed {
			t.Errorf("%s allowed", raw)
		}
	}
}

func TestDownloadRefusesLoopback(t *testing.T) {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("audio"))
	}))
	defer srv.Close()

	dir := t.TempDir()
	d := &Downloader{}

	// literal address
	dst := filepath.Join(dir, "a")
	_, err := d.Download(context.Background(), srv.URL+"/song.flac?sig=secret", dst)
	if code(err) != models.CodeSourceNotAllowed {
		t.Errorf("literal loopback: %v", err)
	}
	noFile(t, dst)

	// a name that resolves to loopback: refused by the dialer after dns
	_, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
	dst = filepath.Join(dir, "b")
	_, err = d.Download(context.Background(), "https://localhost:"+port+"/song.flac?sig=secret", dst)
	if code(err) != models.CodeSourceNotAllowed || !errors.Is(err, security.ErrPrivateAddress) {
		t.Errorf("localhost after dns: %v", err)
	}
	if strings.Contains(err.Error(), "secret") {
		t.Errorf("error holds the url query: %v", err)
	}
	noFile(t, dst)

	// plain http without AllowInsecure
	plain := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	defer plain.Close()
	_, err = d.Download(context.Background(), plain.URL, filepath.Join(dir, "c"))
	if code(err) != models.CodeSourceNotAllowed {
		t.Errorf("http: %v", err)
	}
}

// pinned is a downloader whose connections all go to srv, so a public
// looking first url reaches the test server and the redirect rules can
// be checked with AllowInsecure=false.
func pinned(d *Downloader, srv *httptest.Server) {
	d.once.Do(func() {})
	addr := srv.Listener.Addr().String()
	d.client = &http.Client{
		Transport: &http.Transport{
			DialContext: func(ctx context.Context, network, _ string) (net.Conn, error) {
				return (&net.Dialer{}).DialContext(ctx, network, addr)
			},
			TLSClientConfig: &tls.Config{InsecureSkipVerify: true},
		},
		CheckRedirect: d.redirect,
	}
}

func TestDownloadRedirects(t *testing.T) {
	var target string
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/redirect":
			http.Redirect(w, r, target, http.StatusFound)
		case "/loop":
			http.Redirect(w, r, "/loop", http.StatusFound)
		default:
			w.Write([]byte("audio data"))
		}
	}))
	defer srv.Close()

	dir := t.TempDir()

	refused := []string{
		"https://127.0.0.1/song.flac",
		"https://10.0.0.8/song.flac",
		"https://169.254.169.254/latest/meta-data",
		"http://storage.example.com/song.flac",
		"file:///etc/passwd",
		"https://evil.example.net/song.flac",
	}

	for i, to := range refused {
		target = to
		d := &Downloader{AllowedHosts: []string{"storage.example.com"}}
		pinned(d, srv)

		dst := filepath.Join(dir, "r"+string(rune('a'+i)))
		_, err := d.Download(context.Background(), "https://storage.example.com/redirect", dst)
		if code(err) != models.CodeSourceNotAllowed {
			t.Errorf("redirect to %s: %v", to, err)
		}
		noFile(t, dst)
	}

	// an allowed redirect is followed
	target = "https://eu.storage.example.com/song.flac"
	d := &Downloader{AllowedHosts: []string{"storage.example.com"}}
	pinned(d, srv)
	info, err := d.Download(context.Background(), "https://storage.example.com/redirect", filepath.Join(dir, "ok"))
	if err != nil || info.Size != int64(len("audio data")) {
		t.Errorf("allowed redirect: %+v %v", info, err)
	}

	// at most 3 hops
	d = &Downloader{}
	pinned(d, srv)
	_, err = d.Download(context.Background(), "https://storage.example.com/loop", filepath.Join(dir, "loop"))
	if code(err) != models.CodeSourceNotAllowed || !strings.Contains(err.Error(), "redirects") {
		t.Errorf("redirect loop: %v", err)
	}
}

func TestDownloadSuccessAndHash(t *testing.T) {
	body := strings.Repeat("pcm-bytes-", 10000)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != "air-test" {
			t.Errorf("user agent %q", r.Header.Get("User-Agent"))
		}
		w.Header().Set("Content-Type", "audio/flac")
		w.Write([]byte(body))
	}))
	defer srv.Close()

	dst := filepath.Join(t.TempDir(), "original.flac")
	d := &Downloader{AllowInsecure: true, UserAgent: "air-test", MaxSize: int64(len(body))}

	info, err := d.Download(context.Background(), srv.URL+"/song.flac", dst)
	if err != nil {
		t.Fatal(err)
	}

	sum := sha256.Sum256([]byte(body))
	if info.SHA256 != hex.EncodeToString(sum[:]) || info.Size != int64(len(body)) || info.ContentType != "audio/flac" {
		t.Errorf("info = %+v", info)
	}

	data, _ := os.ReadFile(dst)
	if string(data) != body {
		t.Error("file content differs")
	}
	if st, _ := os.Stat(dst); st.Mode().Perm() != 0o600 {
		t.Errorf("mode %v", st.Mode().Perm())
	}

	// never overwrites an existing file
	if _, err := d.Download(context.Background(), srv.URL+"/song.flac", dst); err == nil {
		t.Error("existing destination overwritten")
	}
}

func TestDownloadMaxSize(t *testing.T) {
	body := strings.Repeat("x", 4096)

	// announced length
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(body))
	}))
	defer srv.Close()

	// streamed without length
	chunked := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		for i := 0; i < 4; i++ {
			w.Write([]byte(body[:1024]))
			w.(http.Flusher).Flush()
		}
	}))
	defer chunked.Close()

	dir := t.TempDir()
	d := &Downloader{AllowInsecure: true, MaxSize: 1000}

	for i, u := range []string{srv.URL, chunked.URL} {
		dst := filepath.Join(dir, string(rune('a'+i)))
		_, err := d.Download(context.Background(), u, dst)
		if code(err) != models.CodeFileTooLarge {
			t.Errorf("%s: %v", u, err)
		}
		noFile(t, dst)
	}
}

func TestDownloadStatus(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/expired":
			w.WriteHeader(http.StatusForbidden)
			w.Write([]byte("<Error><Message>Request has expired</Message></Error>"))
		case "/denied":
			w.WriteHeader(http.StatusForbidden)
		case "/missing":
			w.WriteHeader(http.StatusNotFound)
		case "/broken":
			w.WriteHeader(http.StatusBadGateway)
		case "/empty":
		}
	}))
	defer srv.Close()

	dir := t.TempDir()
	d := &Downloader{AllowInsecure: true}

	cases := map[string]string{
		"/expired": models.CodeSourceExpired,
		"/denied":  models.CodeSourceUnavailable,
		"/missing": models.CodeSourceUnavailable,
		"/broken":  models.CodeSourceUnavailable,
		"/empty":   models.CodeInvalidAudio,
	}

	for path, want := range cases {
		dst := filepath.Join(dir, strings.Trim(path, "/"))
		_, err := d.Download(context.Background(), srv.URL+path, dst)
		if code(err) != want {
			t.Errorf("%s: %v, want %s", path, err, want)
		}
		noFile(t, dst)
	}

	var e *models.ProviderError
	_, err := d.Download(context.Background(), srv.URL+"/broken", filepath.Join(dir, "b2"))
	if errors.As(err, &e) && !e.Retryable {
		t.Error("a 502 is retryable")
	}
}

func TestDownloadCancelled(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-r.Context().Done()
	}))
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	d := &Downloader{AllowInsecure: true}
	_, err := d.Download(ctx, srv.URL, filepath.Join(t.TempDir(), "x"))
	if code(err) != models.CodeCancelled {
		t.Errorf("cancelled: %v", err)
	}
}

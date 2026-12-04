package demucs

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// entry is one file of a test archive.
type entry struct {
	name string
	data string
}

// pack builds a ZIP of the entries.
func pack(t *testing.T, entries ...entry) []byte {
	t.Helper()

	var b bytes.Buffer
	z := zip.NewWriter(&b)
	for _, e := range entries {
		f, err := z.CreateHeader(&zip.FileHeader{Name: e.name, Method: zip.Store})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.Write([]byte(e.data)); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}

	return b.Bytes()
}

// save writes an archive into a new folder and returns its path and an empty target folder.
func save(t *testing.T, archive []byte) (string, string) {
	t.Helper()

	root := t.TempDir()
	p := filepath.Join(root, "a.zip")
	if err := os.WriteFile(p, archive, 0o600); err != nil {
		t.Fatal(err)
	}

	dir := filepath.Join(root, "stems")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}

	return p, dir
}

const manifest = `{"model":"htdemucs","version":"demucs 4.0.1","format":"wav","bits":16,"sample_rate":44100,"channels":2,
"duration_seconds":1.5,"gain":1,"features":{"vocals_energy_ratio":0.25,"vocals_rms_dbfs":null,"vocals_detected":true},
"data":{"vocal_segments":[{"start":0.1,"end":1.4}]},
"stems":[{"name":"vocals","file":"vocals.wav","bytes":3},{"name":"instrumental","file":"instrumental.wav","bytes":4}]}`

func TestSeparate(t *testing.T) {
	payload := pack(t, entry{"manifest.json", manifest}, entry{"vocals.wav", "abc"}, entry{"instrumental.wav", "abcd"}, entry{"extra.txt", "x"})

	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		if r.URL.Path != "/v1/separate" || q.Get("format") != "wav" || q.Get("bits") != "16" || q.Get("shifts") != "0" || q.Has("overlap") {
			t.Error("unexpected request", r.URL)
		}
		if r.Header.Get("Authorization") != "Bearer test" || r.Header.Get("Content-Type") != "application/octet-stream" {
			t.Error("unexpected headers", r.Header)
		}

		b, err := io.ReadAll(r.Body)
		if err != nil || string(b) != "song" {
			t.Error("wrong upload", err, string(b))
		}

		w.Header().Set("Content-Type", "application/zip")
		w.Write(payload)
	}))
	defer s.Close()

	root := t.TempDir()
	in := filepath.Join(root, "song.wav")
	if err := os.WriteFile(in, []byte("song"), 0o600); err != nil {
		t.Fatal(err)
	}

	c := New(s.URL + "/")
	c.Token = "test"
	shifts := 0
	dir := filepath.Join(root, "stems")

	res, err := c.Separate(context.Background(), in, dir, Options{Format: "wav", Bits: 16, Shifts: &shifts})
	if err != nil {
		t.Fatal(err)
	}

	if res.Model != "htdemucs" || res.DurationSeconds != 1.5 || len(res.Files) != 2 {
		t.Fatalf("unexpected result: %+v", res)
	}
	if res.Features["vocals_energy_ratio"] != 0.25 || res.Features["vocals_detected"] != true {
		t.Errorf("features: %v", res.Features)
	}
	if v, ok := res.Features["vocals_rms_dbfs"]; !ok || v != nil {
		t.Errorf("a null feature must stay null: %v", res.Features)
	}

	if b, _ := os.ReadFile(res.Files["instrumental"]); string(b) != "abcd" || res.Files["instrumental"] != filepath.Join(dir, "instrumental.wav") {
		t.Errorf("instrumental: %q at %s", b, res.Files["instrumental"])
	}

	// only the stems stay: no archive, no entry the manifest does not list
	list, _ := os.ReadDir(dir)
	if len(list) != 2 {
		t.Errorf("folder holds %d files, want 2", len(list))
	}
}

func TestUnpackRejects(t *testing.T) {
	m := func(stems string) string {
		return `{"model":"htdemucs","format":"wav","stems":[` + stems + `]}`
	}

	cases := map[string][]entry{
		"no manifest":    {{"vocals.wav", "abc"}},
		"no stems":       {{"manifest.json", m("")}},
		"path traversal": {{"manifest.json", m(`{"name":"vocals","file":"../vocals.wav","bytes":3}`)}, {"../vocals.wav", "abc"}},
		"traversal name": {{"manifest.json", m(`{"name":"../../x","file":"../../x.wav","bytes":3}`)}, {"../../x.wav", "abc"}},
		"absolute":       {{"manifest.json", m(`{"name":"vocals","file":"/etc/vocals.wav","bytes":3}`)}, {"/etc/vocals.wav", "abc"}},
		"other name":     {{"manifest.json", m(`{"name":"vocals","file":"drums.wav","bytes":3}`)}, {"drums.wav", "abc"}},
		"missing entry":  {{"manifest.json", m(`{"name":"vocals","file":"vocals.wav","bytes":3}`)}},
		"wrong size":     {{"manifest.json", m(`{"name":"vocals","file":"vocals.wav","bytes":2}`)}, {"vocals.wav", "abc"}},
		"over the limit": {{"manifest.json", m(`{"name":"vocals","file":"vocals.wav","bytes":9}`)}, {"vocals.wav", "abcdefghi"}},
		"listed twice":   {{"manifest.json", m(`{"name":"vocals","file":"vocals.wav","bytes":3},{"name":"vocals","file":"vocals.wav","bytes":3}`)}, {"vocals.wav", "abc"}},
		"wrong format":   {{"manifest.json", `{"format":"exe","stems":[{"name":"vocals","file":"vocals.exe","bytes":3}]}`}, {"vocals.exe", "abc"}},
	}

	for name, entries := range cases {
		archive, dir := save(t, pack(t, entries...))

		if _, err := Unpack(archive, dir, 8); err == nil {
			t.Errorf("%s: no error", name)
		}

		// nothing is left behind, inside or next to the folder
		if list, _ := os.ReadDir(dir); len(list) != 0 {
			t.Errorf("%s: %d files left in the folder", name, len(list))
		}
		if list, _ := os.ReadDir(filepath.Dir(dir)); len(list) != 2 {
			t.Errorf("%s: a file escaped the folder", name)
		}
	}
}

func TestSeparateLimit(t *testing.T) {
	// an archive larger than the stems may be is cut off while it downloads
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/zip")
		w.Write(bytes.Repeat([]byte{0}, maxStems*16+2*maxManifest+1))
	}))
	defer s.Close()

	root := t.TempDir()
	in := filepath.Join(root, "song.wav")
	os.WriteFile(in, []byte("song"), 0o600)
	dir := filepath.Join(root, "stems")

	_, err := New(s.URL).Separate(context.Background(), in, dir, Options{MaxStemBytes: 16})
	if err == nil || !strings.Contains(err.Error(), "larger") {
		t.Fatalf("want a size error, got %v", err)
	}
	if list, _ := os.ReadDir(dir); len(list) != 0 {
		t.Errorf("%d files left", len(list))
	}
}

func TestErrors(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/readyz":
			w.Write([]byte(`{"status":"ready","model":"htdemucs","device":"cpu","version":"demucs 4.0.1","sources":["drums","bass","other","vocals"],"sample_rate":44100,"channels":2}`))
		case "/redirect/v1/separate":
			http.Redirect(w, r, "/elsewhere", http.StatusTemporaryRedirect)
		default:
			io.Copy(io.Discard, r.Body)
			w.Header().Set("Retry-After", "10")
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusTooManyRequests)
			w.Write([]byte(`{"code":"busy","message":"Worker busy; retry later"}`))
		}
	}))
	defer s.Close()

	info, err := New(s.URL).Ready(context.Background())
	if err != nil || info.Model != "htdemucs" || info.SampleRate != 44100 || len(info.Sources) != 4 {
		t.Fatalf("ready: %+v %v", info, err)
	}

	root := t.TempDir()
	in := filepath.Join(root, "song.wav")
	os.WriteFile(in, []byte("song"), 0o600)

	var api *APIError
	_, err = New(s.URL).Separate(context.Background(), in, filepath.Join(root, "stems"), Options{})
	if !errors.As(err, &api) || api.Status != 429 || api.Code != "busy" || api.RetryAfter != "10" || api.Message == "" {
		t.Fatalf("unexpected error: %#v", err)
	}

	// a redirect is never followed with the audio
	_, err = New(s.URL+"/redirect").Separate(context.Background(), in, filepath.Join(root, "stems"), Options{})
	if !errors.As(err, &api) || api.Status != http.StatusTemporaryRedirect {
		t.Fatalf("redirect: %#v", err)
	}

	if _, err := New(s.URL).Separate(context.Background(), filepath.Join(root, "missing.wav"), root, Options{}); err == nil {
		t.Fatal("a missing input must fail")
	}
}

package structure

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
	"testing"

	"github.com/angels-you/air/models/section"
)

// TestRecognize sends the raw bytes with the key and reads the answer of
// the common interface.
func TestRecognize(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if r.Method != "POST" || r.URL.Path != "/v1/structure" || r.Header.Get("Authorization") != "Bearer secret" ||
			r.Header.Get("Content-Type") != "application/octet-stream" || string(b) != "audio" || r.ContentLength != 5 {
			t.Errorf("bad request: %s %s %q length %d", r.Method, r.URL.Path, b, r.ContentLength)
		}

		io.WriteString(w, `{"provider":"songformer","duration":190.5,"segments":[
			{"start":0,"end":14,"label":"intro"},
			{"start":14,"end":42,"label":"verse","confidence":0.91},
			{"start":42,"end":70,"label":"chorus"}],
			"model":"SongFormer","version":"weights a75880ed1b73","device":"cpu","processing_ms":81234,"window_seconds":60}`)
	}))
	defer s.Close()

	c := New(s.URL + "/")
	c.APIKey = "secret"

	path := filepath.Join(t.TempDir(), "a.wav")
	if err := os.WriteFile(path, []byte("audio"), 0o600); err != nil {
		t.Fatal(err)
	}

	// Client is a Recognizer
	var rec Recognizer = c

	res, err := rec.Structure(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}

	if res.Provider != "songformer" || res.Duration != 190.5 || len(res.Segments) != 3 || res.Model != "SongFormer" || res.Device != "cpu" || res.ProcessingMS != 81234 {
		t.Fatalf("%+v", res)
	}
	if s := res.Segments[1]; s.Start != 14 || s.End != 42 || s.Label != Verse || s.Confidence == nil || *s.Confidence != 0.91 {
		t.Fatalf("%+v", s)
	}
	if res.Segments[0].Confidence != nil {
		t.Fatal("a confidence the service did not give")
	}

	if _, err := c.Recognize(context.Background(), nil, 0); err == nil {
		t.Fatal("nil audio")
	}
	if _, err := c.Structure(context.Background(), filepath.Join(t.TempDir(), "none.wav")); err == nil {
		t.Fatal("no file")
	}
}

// TestMinimal reads an answer with the three required fields only.
func TestMinimal(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"provider":"other","duration":12,"segments":null}`)
	}))
	defer s.Close()

	res, err := (&Client{BaseURL: s.URL}).Recognize(context.Background(), strings.NewReader("audio"), 0)
	if err != nil || res.Provider != "other" || res.Segments == nil || len(res.Segments) != 0 {
		t.Fatalf("%+v %v", res, err)
	}
}

// TestErrors keeps the status, the code and the message of the service.
func TestErrors(t *testing.T) {
	health := `{"status":"loading","provider":"songformer","error":""}`

	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/structure":
			w.Header().Set("Retry-After", "10")
			w.WriteHeader(429)
			io.WriteString(w, `{"error":{"code":"busy","message":"a track is being analyzed"}}`)
		case "/readyz":
			w.WriteHeader(503)
			io.WriteString(w, health)
		default:
			w.WriteHeader(502)
			io.WriteString(w, "bad gateway")
		}
	}))
	defer s.Close()

	ctx := context.Background()
	c := New(s.URL)

	var e *Error

	_, err := c.Recognize(ctx, strings.NewReader("audio"), 5)
	if !errors.As(err, &e) || e.Status != 429 || e.Code != "busy" || e.RetryAfter != "10" || e.Message != "a track is being analyzed" {
		t.Fatalf("%v", err)
	}

	// /readyz answers 503 with the health body
	h, err := c.Ready(ctx)
	if !errors.As(err, &e) || e.Status != 503 || e.Code != "not_ready" || h == nil || h.Status != "loading" {
		t.Fatalf("%v %+v", err, h)
	}

	health = `{"status":"failed","provider":"songformer","error":"OSError: no weights"}`
	if _, err = c.Ready(ctx); !errors.As(err, &e) || e.Code != "model_unavailable" || e.Message != "OSError: no weights" {
		t.Fatalf("%v", err)
	}

	if _, err = c.Health(ctx); !errors.As(err, &e) || e.Status != 502 || e.Code != "" || e.Message != "bad gateway" {
		t.Fatalf("%v", err)
	}

	// a redirect is not followed with the key and the audio
	r := httptest.NewServer(http.RedirectHandler(s.URL, http.StatusFound))
	defer r.Close()
	if _, err = New(r.URL).Health(ctx); !errors.As(err, &e) || e.Status != 302 {
		t.Fatalf("redirect: %v", err)
	}
}

// TestReady reads the health of a loaded service.
func TestReady(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"status":"ready","provider":"songformer","model":"SongFormer","version":"v","device":"cuda","error":""}`)
	}))
	defer s.Close()

	h, err := New(s.URL).Ready(context.Background())
	if err != nil || h.Status != "ready" || h.Device != "cuda" || h.Provider != "songformer" {
		t.Fatalf("%+v %v", h, err)
	}
}

// TestClean drops what is not a section and puts the rest in order.
func TestClean(t *testing.T) {
	nan, half := math.NaN(), 0.5

	got := Clean([]Segment{
		{Start: 30, End: 60, Label: " Chorus "},
		{Start: 0, End: 14, Label: "intro", Confidence: &nan},
		{Start: 14, End: 14, Label: "verse"}, // empty
		{Start: 14, End: 31, Label: "verse", Confidence: &half},
		{Start: 60, End: 70, Label: ""},             // no label
		{Start: -1, End: 5, Label: "intro"},         // before the track
		{Start: nan, End: 80, Label: "outro"},       // not a time
		{Start: 40, End: 55, Label: "bridge"},       // inside the chorus
		{Start: 58, End: 75, Label: "outro"},        // starts before the chorus ends
		{Start: 75, End: math.Inf(1), Label: "end"}, // not a time
	})

	want := []Segment{
		{Start: 0, End: 14, Label: "intro"},
		{Start: 14, End: 31, Label: "verse", Confidence: &half},
		{Start: 31, End: 60, Label: "chorus"},
		{Start: 60, End: 75, Label: "outro"},
	}

	if len(got) != len(want) {
		t.Fatalf("%+v", got)
	}
	for i, w := range want {
		g := got[i]
		if g.Start != w.Start || g.End != w.End || g.Label != w.Label || (g.Confidence == nil) != (w.Confidence == nil) {
			t.Errorf("%d: %+v, want %+v", i, g, w)
		}
	}

	if got := Clean(nil); got == nil || len(got) != 0 {
		t.Fatalf("%+v", got)
	}

	// the labels come out as section types
	got = Clean([]Segment{{Start: 0, End: 1, Label: "START"}, {Start: 1, End: 2, Label: "Inst"}, {Start: 2, End: 3, Label: "pre-chorus"}, {Start: 3, End: 4, Label: "drop"}})
	if len(got) != 4 || got[0].Label != Silence || got[1].Label != Instrumental || got[2].Label != Pre || got[3].Label != Unknown {
		t.Fatalf("%+v", got)
	}
}

// TestType translates the names of the models into the section types.
func TestType(t *testing.T) {
	for label, want := range map[string]section.Type{
		"intro": section.Intro, " Verse ": section.Verse, "CHORUS": section.Chorus, "bridge": section.Bridge,
		"pre": section.Pre, "pre-chorus": section.Pre, "prechorus": section.Pre,
		"inst": section.Instrumental, "instrumental": section.Instrumental,
		"solo": section.Solo, "break": section.Break, "outro": section.Outro,
		"silence": section.Silence, "start": section.Silence, "end": section.Silence,
		"unknown": section.Unknown, "drop": section.Unknown, "": section.Unknown,
	} {
		if got := Type(label); got != want {
			t.Errorf("%q = %q, want %q", label, got, want)
		}
	}

	// every section type is a label of the interface
	for _, v := range section.TypeIndexes() {
		if Type(string(v)) != v {
			t.Errorf("%q is not kept", v)
		}
	}
}

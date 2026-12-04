package mert

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestEmbed checks the request and the decoding of both layer forms.
func TestEmbed(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		if r.URL.Path != "/v1/embed" || q.Get("layer") != "7" || q.Get("segments") != "true" || q.Get("normalize") != "false" || q.Get("window_seconds") != "2.5" {
			t.Errorf("query %s", r.URL.RawQuery)
		}
		if r.Header.Get("Authorization") != "Bearer test" {
			t.Error("no bearer")
		}

		b, _ := io.ReadAll(r.Body)
		if string(b) != "audio" {
			t.Errorf("body %q", b)
		}

		io.WriteString(w, `{"layer":7,"dimensions":2,"embedding":[0.6,0.8],"segments":[{"start":0,"end":5,"embedding":[1,0]}],"window_similarity":{"adjacent_mean":null}}`)
	}))
	defer s.Close()

	c, err := New(s.URL, "test", nil)
	if err != nil {
		t.Fatal(err)
	}

	r, err := c.Embed(context.Background(), strings.NewReader("audio"), 5, Options{Layer: "7", WindowSeconds: 2.5, Segments: true, Raw: true})
	if err != nil {
		t.Fatal(err)
	}

	if r.Layer != "7" || len(r.Embedding) != 2 || len(r.Segments) != 1 || r.WindowSimilarity.AdjacentMean != nil {
		t.Fatalf("%+v", r)
	}
}

// TestLayerMean reads the string form.
func TestLayerMean(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.RawQuery != "" {
			t.Errorf("defaults must send no query: %s", r.URL.RawQuery)
		}

		io.WriteString(w, `{"layer":"mean","dimensions":1,"embedding":[1]}`)
	}))
	defer s.Close()

	c, _ := New(s.URL, "", nil)
	r, err := c.Embed(context.Background(), strings.NewReader("x"), 1, Options{})
	if err != nil || r.Layer != LayerMean {
		t.Fatalf("%+v %v", r, err)
	}
}

// TestInvalid refuses a vector of a wrong length.
func TestInvalid(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"layer":"mean","dimensions":3,"embedding":[1,0]}`)
	}))
	defer s.Close()

	c, _ := New(s.URL, "", nil)
	_, err := c.Embed(context.Background(), strings.NewReader("x"), 1, Options{})
	if err == nil {
		t.Fatal("a short vector passed")
	}

	if Valid([]float32{float32(math.NaN())}, 1) == nil || Valid([]float32{float32(math.Inf(1))}, 1) == nil {
		t.Fatal("NaN or Inf passed")
	}
}

// TestError reads the error body and Retry-After.
func TestError(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "5")
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"code":"busy","message":"Inference worker busy"}}`)
	}))
	defer s.Close()

	c, _ := New(s.URL, "", nil)
	_, err := c.Embed(context.Background(), strings.NewReader("x"), 1, Options{})

	var e *Error
	if !errors.As(err, &e) || e.Status != 429 || e.Code != "busy" || e.RetryAfter != "5" {
		t.Fatal(err)
	}

	err = c.Ready(context.Background())
	if !errors.As(err, &e) || e.Status != 429 {
		t.Fatal(err)
	}
}

// TestNew refuses urls that are not plain http bases.
func TestNew(t *testing.T) {
	for _, u := range []string{"", "mert:8080", "ftp://mert", "http://user@mert", "http://mert?x=1"} {
		if _, err := New(u, "", nil); err == nil {
			t.Errorf("%q accepted", u)
		}
	}
}

// TestCosine of known vectors.
func TestCosine(t *testing.T) {
	v, err := Cosine([]float32{1, 0}, []float32{1, 1})
	if err != nil || math.Abs(v-math.Sqrt2/2) > 1e-9 {
		t.Fatal(v, err)
	}

	if _, err = Cosine([]float32{0, 0}, []float32{1, 1}); err == nil {
		t.Fatal("zero vector passed")
	}
}

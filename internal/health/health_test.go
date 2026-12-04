package health

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type text string

func (t text) WritePrometheus(w io.Writer) { io.WriteString(w, string(t)) }

func TestEndpoints(t *testing.T) {
	ok := true
	s := &Server{
		Probes: map[string]Probe{"nats": ProbeFunc(func(context.Context) error {
			if ok {
				return nil
			}
			return errors.New("down")
		})},
		Metrics: text("reporter_active_jobs 0\n"),
	}
	srv := httptest.NewServer(s.Handler())
	defer srv.Close()

	get := func(path string) (int, string) {
		r, err := http.Get(srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		b, _ := io.ReadAll(r.Body)
		return r.StatusCode, string(b)
	}

	if c, _ := get("/health"); c != 200 {
		t.Fatal(c)
	}
	if c, _ := get("/ready"); c != 200 {
		t.Fatal(c)
	}
	ok = false
	if c, b := get("/ready"); c != 503 || !strings.Contains(b, "down") {
		t.Fatal(c, b)
	}
	if c, b := get("/metrics"); c != 200 || !strings.Contains(b, "reporter_active_jobs") {
		t.Fatal(c, b)
	}
	if c, _ := get("/providers"); c != 404 {
		t.Fatal(c)
	}
}

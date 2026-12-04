// Package health is the small HTTP server of AIR on HEALTH_PORT: no job
// api, no token, for docker, kubernetes and Prometheus only.
//
//	GET /health     liveness: the process answers
//	GET /ready      readiness: every probe (nats, ffmpeg, temp folder)
//	GET /providers  the state of every registered provider (no secrets)
//	GET /metrics    Prometheus text format (METRICS_ENABLED)
package health

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"time"
)

// Probe is a dependency that is ready or not.
type Probe interface {
	Ready(ctx context.Context) error
}

// ProbeFunc is a function probe.
type ProbeFunc func(ctx context.Context) error

// Ready calls the function.
func (f ProbeFunc) Ready(ctx context.Context) error { return f(ctx) }

// Metrics writes the Prometheus text.
type Metrics interface {
	WritePrometheus(w io.Writer)
}

// Server answers health, readiness and metrics.
type Server struct {
	Probes    map[string]Probe
	Metrics   Metrics                       // nil: /metrics is 404
	Providers func(ctx context.Context) any // nil: /providers is 404
}

// Handler is the router.
func (a *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", a.health)
	mux.HandleFunc("GET /ready", a.ready)

	if a.Metrics != nil {
		mux.HandleFunc("GET /metrics", a.metrics)
	}

	if a.Providers != nil {
		mux.HandleFunc("GET /providers", a.providers)
	}

	return mux
}

// health answers the liveness.
func (a *Server) health(w http.ResponseWriter, r *http.Request) {
	reply(w, map[string]any{"ok": true}, http.StatusOK)
}

// ready asks every probe; 503 with the failed ones.
func (a *Server) ready(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()

	failed := map[string]string{}
	for name, p := range a.Probes {
		err := p.Ready(ctx)
		if err != nil {
			failed[name] = err.Error()
		}
	}

	if len(failed) > 0 {
		reply(w, map[string]any{"ok": false, "errors": failed}, http.StatusServiceUnavailable)
		return
	}

	reply(w, map[string]any{"ok": true}, http.StatusOK)
}

// providers answers the provider states.
func (a *Server) providers(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 10*time.Second)
	defer cancel()

	reply(w, a.Providers(ctx), http.StatusOK)
}

// metrics writes the counters.
func (a *Server) metrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	a.Metrics.WritePrometheus(w)
}

// reply writes json with status.
func reply(w http.ResponseWriter, v any, status int) {
	body, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	w.Write(body)
}

// Serve listens on lis until ctx is done, then stops within shutdown.
func (a *Server) Serve(ctx context.Context, lis net.Listener, shutdown time.Duration) error {
	srv := &http.Server{
		Handler:           a.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       time.Minute,
	}

	errc := make(chan error, 1)
	go func() {
		err := srv.Serve(lis)
		if errors.Is(err, http.ErrServerClosed) {
			err = nil
		}
		errc <- err
	}()

	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
	}

	stop, cancel := context.WithTimeout(context.Background(), shutdown)
	defer cancel()

	err := srv.Shutdown(stop)
	if errors.Is(err, context.DeadlineExceeded) {
		return srv.Close()
	}

	return err
}

// Package runpod connects AIR to a load-balanced CLAP worker.
package runpod

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"

	clap "github.com/angels-you/air/services/clap/client"
)

// MaxAudioBytes leaves room for the dictionaries and multipart envelope.
const MaxAudioBytes = 29_000_000

var endpointID = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,62}$`)

type Config struct {
	BundleFull     bool          `env:"BUNDLE_FULL"`
	BundleEndpoint string        `env:"BUNDLE_ENDPOINT"`
	BundleWait     time.Duration `env:"BUNDLE_WAIT"`
	Enabled        bool          `env:"ENABLED"`
	API            string        `env:"API" json:"-"`
	Endpoint       string        `env:"ENDPOINT"`
	Timeout        time.Duration `env:"TIMEOUT"`
	EstimateUSD    float64       `env:"ESTIMATE_USD"`
}

// Check validates settings locally so that monitoring never starts paid workers.
func (a Config) Check() error {
	switch {
	case !a.Enabled:
		return errors.New("remote analysis requires RUNPOD_ENABLED=true")
	case !endpointID.MatchString(a.Endpoint):
		return errors.New("RUNPOD_ENDPOINT must be an endpoint ID")
	case strings.TrimSpace(a.API) == "" || strings.ContainsAny(a.API, " \r\n\t"):
		return errors.New("missing or invalid RUNPOD_API")
	case a.Timeout <= 0:
		return errors.New("RUNPOD_TIMEOUT must be positive")
	case a.EstimateUSD < 0 || math.IsNaN(a.EstimateUSD) || math.IsInf(a.EstimateUSD, 0):
		return errors.New("invalid RUNPOD_ESTIMATE_USD")
	}
	return nil
}

type Client struct{ clap *clap.Client }

// New pins the target host and never follows redirects with audio or credentials.
func New(cfg Config, transport http.RoundTripper) (*Client, error) {
	if err := cfg.Check(); err != nil {
		return nil, err
	}
	c := &Client{}
	h := &http.Client{Transport: transport, Timeout: cfg.Timeout, CheckRedirect: c.noRedirect}
	remote, err := clap.New("https://"+cfg.Endpoint+".api.runpod.ai", cfg.API, h)
	if err != nil {
		return nil, err
	}
	c.clap = remote
	return c, nil
}

// noRedirect rejects redirection to a different endpoint.
func (a *Client) noRedirect(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

// Upload sends one audio body. Never replay a possibly billed POST.
func (a *Client) Upload(ctx context.Context, audio io.Reader, size int64, opt clap.Options) (*clap.Result, error) {
	if size <= 0 || size > MaxAudioBytes {
		return nil, fmt.Errorf("audio outside Runpod upload limit (%d bytes)", size)
	}
	return a.clap.Analyze(ctx, audio, size, "audio.mp3", opt)
}

// Ready retries only read-only probes. A request that caused a cold start
// may hang at the proxy even after the worker starts answering /ping.
func (a *Client) Ready(ctx context.Context) (*clap.Info, error) {
	return a.probe(ctx, 4)
}

// probe bounds retries of the read-only readiness check independently of uploads.
func (a *Client) probe(ctx context.Context, maxTimeouts int) (*clap.Info, error) {
	retried := false
	for attempt := 0; ; attempt++ {
		probe, cancel := context.WithTimeout(ctx, 12*time.Second)
		info, err := a.clap.Info(probe)
		cancel()
		var gateway *clap.Error
		delay := 2 * time.Second
		switch {
		case errors.Is(err, context.DeadlineExceeded):
			if attempt >= maxTimeouts || ctx.Err() != nil {
				return nil, err
			}
		case !retried && errors.As(err, &gateway) && (gateway.Status == 502 || gateway.Status == 503 || gateway.Status == 504):
			retried = true
			seconds, _ := strconv.Atoi(gateway.RetryAfter)
			if seconds > 135 {
				return nil, err
			}
			delay = time.Duration(max(60, seconds)) * time.Second
		default:
			return info, err
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(delay):
		}
	}
}

// AnalyzeFile validates the model before sending the prepared audio exactly once.
func (a *Client) AnalyzeFile(ctx context.Context, path string, opt clap.Options, model, revision string) (*clap.Result, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	stat, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if stat.Size() > MaxAudioBytes {
		return nil, &clap.Error{Status: 413, Code: "too_long", Message: "prepared audio exceeds the Runpod request limit"}
	}
	info, err := a.Ready(ctx)
	if err != nil {
		return nil, a.failure(ctx, err)
	}
	if info.Bundle != "" || !a.matches(info, model, revision) {
		return nil, errors.New("Runpod CLAP model, revision or device mismatch")
	}
	result, err := a.Upload(ctx, f, stat.Size(), opt)
	if err != nil {
		return nil, a.failure(ctx, err)
	}
	if !a.matches(&result.Info, info.Model, info.Revision) || result.DurationSeconds <= 0 {
		return nil, errors.New("invalid Runpod CLAP result")
	}
	return result, nil
}

// matches ensures the GPU is serving the requested embedding space.
func (a *Client) matches(info *clap.Info, model, revision string) bool {
	return info.Device == "cuda" && info.Dimensions == 512 && info.Model != "" && info.Revision != "" && (model == "" || info.Model == model) && (revision == "" || info.Revision == revision)
}

// failure keeps gateway response bodies out of reports and logs.
func (a *Client) failure(ctx context.Context, err error) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	var e *clap.Error
	if errors.As(err, &e) {
		clean := &clap.Error{Status: e.Status, Message: "Runpod CLAP request failed"}
		if e.Status == http.StatusBadGateway {
			clean.Code = "model_unavailable"
		}
		return clean
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return context.DeadlineExceeded
	}
	return errors.New("Runpod CLAP transport or response error")
}

package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/angels-you/air/internal/runpod"
	clap "github.com/angels-you/air/services/clap/client"
)

type transport struct {
	calls    int
	response string
	status   int
}

// RoundTrip records authenticated requests without contacting Runpod.
func (a *transport) RoundTrip(req *http.Request) (*http.Response, error) {
	a.calls++
	if req.Header.Get("Authorization") != "Bearer test" {
		return nil, errors.New("incorrect authorization")
	}
	if req.URL.Path == "/v1/analyze" {
		if req.Method != "POST" || req.URL.Host != "abc.api.runpod.ai" {
			return nil, errors.New("unexpected endpoint")
		}
		data, err := io.ReadAll(req.Body)
		if err != nil || bytes.Contains(data, []byte("private.mp3")) || !bytes.Contains(data, []byte("audio.mp3")) {
			return nil, errors.New("unexpected upload")
		}
	}
	return &http.Response{StatusCode: a.status, Body: io.NopCloser(strings.NewReader(a.response))}, nil
}

// TestDeployment checks the zero-idle configuration and reuse of the named endpoint.
func TestDeployment(t *testing.T) {
	t.Chdir("../..")
	body, err := os.ReadFile(config)
	if err != nil {
		t.Fatal(err)
	}
	var cfg struct {
		Workers struct{ Min, Max, IdleTimeout int }
		Env     map[string]string
		Type    string
	}
	if err = json.Unmarshal(body, &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg.Workers.Min != 0 || cfg.Workers.Max != 1 || cfg.Workers.IdleTimeout != 5 || cfg.Env["CLAP_DEVICE"] != "cuda" || cfg.Env["HEALTH_CHECK_PATH"] != "/ping" || cfg.Type != "LOAD_BALANCER" {
		t.Fatal("unexpected endpoint defaults")
	}
	tr := &transport{status: 200, response: `{"endpoints":[` + string(body) + `]}`}
	c := client{key: "test", http: &http.Client{Transport: tr}}
	if err = c.deploy(config); err != nil || tr.calls != 1 {
		t.Fatal("unexpected deployment", err, tr.calls)
	}
}

// TestBundleDeployment reuses only the configured four-model endpoint.
func TestBundleDeployment(t *testing.T) {
	t.Chdir("../..")
	t.Setenv("RUNPOD_API", "test")
	data, err := os.ReadFile("cmd/runpod/bundle/endpoint.json")
	if err != nil {
		t.Fatal(err)
	}
	tr := &transport{status: 200, response: `{"endpoints":[` + string(data) + `]}`}
	c := client{http: &http.Client{Transport: tr}}
	if err = c.run([]string{"deploy-bundle"}); err != nil || tr.calls != 1 {
		t.Fatal("unexpected bundle deployment", err, tr.calls)
	}
	tr.response = strings.Replace(tr.response, "angelsyou/air-clap:", "different:", 1)
	if err = c.run([]string{"deploy-bundle"}); err == nil || tr.calls != 2 {
		t.Fatal("bundle image mismatch accepted")
	}
}

// TestInvalidID prevents an arbitrary host or API path from receiving the key.
func TestInvalidID(t *testing.T) {
	t.Setenv("RUNPOD_API", "test")
	tr := &transport{}
	c := client{http: &http.Client{Transport: tr}}
	if err := c.run([]string{"bench", "example.org/", "private.mp3"}); err == nil || tr.calls != 0 {
		t.Fatal("invalid id accepted")
	}
}

// TestAnalyze checks file naming, CUDA validation and the saved result.
func TestAnalyze(t *testing.T) {
	tr := &transport{status: 200}
	remote, err := runpod.New(runpod.Config{Enabled: true, Endpoint: "abc", API: "test", Timeout: time.Minute}, tr)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "private.mp3")
	dest := filepath.Join(dir, "001.json")
	if err = os.WriteFile(src, []byte("test audio"), 0600); err != nil {
		t.Fatal(err)
	}
	v := make([]float32, 512)
	v[0] = 1
	r := clap.Result{Info: clap.Info{Dimensions: 512, Device: "cpu"}, Embedding: v, DurationSeconds: 3, ElapsedMS: 121}
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	tr.response = string(data)
	c := client{}
	if err = c.analyze(remote, clap.Options{}, src, dest, 300); err == nil {
		t.Fatal("accepted CPU response")
	}
	tr.response = strings.Replace(tr.response, `"cpu"`, `"cuda"`, 1)
	if err = c.analyze(remote, clap.Options{}, src, dest, 300); err != nil {
		t.Fatal(err)
	}
	data, err = os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	var got sample
	if err = json.Unmarshal(data, &got); err != nil || got.Track != "private.mp3" || got.Result == nil || got.ReadyMS != 300 || got.Result.ElapsedMS != 121 {
		t.Fatal("invalid saved result", err)
	}
}

// TestReadiness checks that a rejected probe does not cause another request.
func TestReadiness(t *testing.T) {
	tr := &transport{status: 401, response: `{"error":{"message":"unauthorized"}}`}
	remote, err := runpod.New(runpod.Config{Enabled: true, Endpoint: "abc", API: "test", Timeout: time.Minute}, tr)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = remote.Ready(t.Context()); err == nil || tr.calls != 1 {
		t.Fatal("expected one rejected probe", err, tr.calls)
	}
	tr.status = 200
	tr.response = `{"device":"cuda","dimensions":512}`
	info, err := remote.Ready(t.Context())
	if err != nil || info.Device != "cuda" || tr.calls != 2 {
		t.Fatal("expected successful probe", err, tr.calls)
	}
}

// TestGatewayRetry exercises the backoff without a real GPU or wall clock delay.
func TestGatewayRetry(t *testing.T) {
	synctest.Test(t, checkGatewayRetry)
}

// checkGatewayRetry verifies that repeated gateway failures stop after one retry.
func checkGatewayRetry(t *testing.T) {
	tr := &transport{status: 502, response: "gateway unavailable"}
	remote, err := runpod.New(runpod.Config{Enabled: true, Endpoint: "abc", API: "test", Timeout: time.Minute}, tr)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	_, err = remote.Ready(t.Context())
	if err == nil || tr.calls != 2 || time.Since(start) != time.Minute {
		t.Fatal(err, tr.calls, time.Since(start))
	}
}

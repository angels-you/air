// Command runpod deploys AIR test workers and benchmarks CLAP on Runpod Serverless.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/angels-you/air/internal/runpod"
	clap "github.com/angels-you/air/services/clap/client"
)

const api = "https://api.runpod.io/v2/"
const config = "cmd/runpod/endpoint.json"

var validID = regexp.MustCompile(`^[a-z0-9-]+$`)

type client struct {
	key  string
	http *http.Client
}

type endpoint struct {
	ID    string `json:"id"`
	Name  string `json:"name"`
	Image string `json:"image"`
	Type  string `json:"type"`
}

type sample struct {
	Track   string       `json:"track"`
	ReadyMS int64        `json:"ready_ms,omitempty"`
	TotalMS int64        `json:"total_ms"`
	Result  *clap.Result `json:"result"`
}

// main loads only the Runpod credential and dispatches one operation.
func main() {
	log.SetFlags(0)
	c := client{http: &http.Client{Timeout: 330 * time.Second, CheckRedirect: noRedirect}}
	if err := c.run(os.Args[1:]); err != nil {
		log.Fatal(err)
	}
}

// noRedirect keeps the key and uploaded audio on the designated host.
func noRedirect(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

// run selects the endpoint explicitly for every operation after deployment.
func (a *client) run(args []string) error {
	usage := errors.New("usage: go run ./cmd/runpod deploy | deploy-bundle | status ID | bench ID FILE...")
	if len(args) == 0 {
		return usage
	}
	a.key = os.Getenv("RUNPOD_API")
	if a.key == "" {
		data, err := os.ReadFile("cmd/runpod/.env")
		if err != nil {
			return err
		}
		for _, line := range strings.Split(string(data), "\n") {
			k, v, ok := strings.Cut(line, "=")
			if ok && strings.TrimSpace(k) == "RUNPOD_API" {
				a.key = strings.Trim(strings.TrimSpace(v), "'\"")
			}
		}
	}
	if a.key == "" {
		return errors.New("RUNPOD_API is missing")
	}
	if len(args) == 1 && args[0] == "deploy" {
		return a.deploy(config)
	}
	if len(args) == 1 && args[0] == "deploy-bundle" {
		return a.deploy("cmd/runpod/bundle/endpoint.json")
	}
	if len(args) < 2 || !validID.MatchString(args[1]) {
		return usage
	}
	switch args[0] {
	case "status":
		return a.status(args[1])
	case "bench":
		if len(args) < 3 {
			return usage
		}
		return a.bench(args[1], args[2:])
	}
	return usage
}

// request calls the control plane without printing credentials or endpoint environment.
func (a *client) request(method, path string, body []byte, out any) error {
	return a.call(method, api+path, body, out)
}

// call sends an authenticated request to one of the two Runpod APIs.
func (a *client) call(method, target string, body []byte, out any) error {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, method, target, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+a.key)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	res, err := a.http.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	data := io.LimitReader(res.Body, 4<<20)
	if res.StatusCode/100 != 2 {
		var failure struct{ Message string }
		_ = json.NewDecoder(data).Decode(&failure)
		return fmt.Errorf("%s %s: %s %s", method, target, res.Status, strings.ReplaceAll(failure.Message, a.key, "***"))
	}
	return json.NewDecoder(data).Decode(out)
}

// deploy reuses the named MVP and never updates an existing service implicitly.
func (a *client) deploy(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var want endpoint
	if err = json.Unmarshal(data, &want); err != nil {
		return err
	}
	var list struct{ Endpoints []endpoint }
	if err = a.request("GET", "serverless", nil, &list); err != nil {
		return err
	}
	for _, e := range list.Endpoints {
		if e.Name != want.Name {
			continue
		}
		if e.Image != want.Image || e.Type != want.Type {
			return fmt.Errorf("%s already exists with a different image or type", want.Name)
		}
		fmt.Println("existing", e.ID, e.Image)
		return nil
	}
	var e endpoint
	if err = a.request("POST", "serverless", data, &e); err != nil {
		return err
	}
	fmt.Println("created", e.ID, e.Image)
	return nil
}

// status reads worker state and endpoint-specific billing without waking a GPU.
func (a *client) status(id string) error {
	// The worker list can include old records after scale-down.
	var health struct {
		Workers struct{ Running, Initializing, Idle, Throttled, Unhealthy int }
	}
	if err := a.call("GET", "https://api.runpod.ai/v2/"+id+"/health", nil, &health); err == nil {
		h := health.Workers
		fmt.Printf("health: running %d, initializing %d, idle %d, throttled %d, unhealthy %d\n", h.Running, h.Initializing, h.Idle, h.Throttled, h.Unhealthy)
	} else {
		fmt.Println("health unavailable", err)
	}
	var workers struct {
		Workers []struct {
			Status, GPUTypeID string
			UptimeSeconds     *int
		}
	}
	if err := a.request("GET", "serverless/"+id+"/workers", nil, &workers); err != nil {
		return err
	}
	fmt.Println("worker records", len(workers.Workers))
	for _, w := range workers.Workers {
		if w.UptimeSeconds == nil {
			fmt.Println(w.Status, w.GPUTypeID, "uptime unknown")
			continue
		}
		fmt.Printf("%s %s %ds\n", w.Status, w.GPUTypeID, *w.UptimeSeconds)
	}
	var billing struct {
		Records []struct {
			TimeBilledMS int64
			TotalAmount  float64
		}
	}
	if err := a.request("GET", "billing/serverless?serverlessId="+id+"&bucketSize=hour&lastN=24", nil, &billing); err != nil {
		return err
	}
	if len(billing.Records) == 0 {
		fmt.Println("last 24 hourly buckets: no billing records available yet")
		return nil
	}
	var ms int64
	var usd float64
	for _, r := range billing.Records {
		ms += r.TimeBilledMS
		usd += r.TotalAmount
	}
	fmt.Printf("last 24 hourly buckets: %d records, %d ms billed, $%.6f\n", len(billing.Records), ms, usd)
	return nil
}

// bench uses the same client and label dictionaries as AIR.
func (a *client) bench(id string, files []string) error {
	var e endpoint
	if err := a.request("GET", "serverless/"+id, nil, &e); err != nil {
		return err
	}
	if e.Name != "air-clap-mvp" || e.Type != "LOAD_BALANCER" || !strings.HasPrefix(e.Image, "angelsyou/air-clap:") {
		return errors.New("expected AIR CLAP MVP endpoint")
	}
	c, err := runpod.New(runpod.Config{Enabled: true, Endpoint: id, API: a.key, Timeout: 330 * time.Second}, a.http.Transport)
	if err != nil {
		return err
	}
	dict, missing := clap.LoadDictionaries("prompts", "genres", "moods", "instruments", "vocals", "activities", "eras")
	if len(missing) > 0 {
		return fmt.Errorf("missing prompts: %v", missing)
	}
	for _, file := range files {
		info, err := os.Stat(file)
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > runpod.MaxAudioBytes {
			return errors.New("expected a non-empty audio file up to 29 MB")
		}
	}
	// A large multipart POST can fail at the proxy while a worker boots.
	// Start it with a small read-only request before sending any music.
	ctx, cancel := context.WithTimeout(context.Background(), 135*time.Second)
	defer cancel()
	start := time.Now()
	info, err := c.Ready(ctx)
	if err != nil {
		return fmt.Errorf("worker startup: %w", err)
	}
	if info.Device != "cuda" || info.Dimensions != 512 || info.Model != "laion/larger_clap_music_and_speech" {
		return errors.New("expected the AIR CLAP model on CUDA")
	}
	ready := time.Since(start).Milliseconds()
	fmt.Printf("worker ready in %d ms\n", ready)
	dir := filepath.Join("out", "runpod", id, start.UTC().Format("20060102T150405.000000000Z"))
	if err = os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	fmt.Println(dir)
	for i, file := range files {
		err = a.analyze(c, clap.Options{Dictionaries: dict}, file, filepath.Join(dir, fmt.Sprintf("%03d.json", i+1)), ready)
		if err != nil {
			return err
		}
		ready = 0
	}
	return nil
}

// analyze records readiness separately from the multipart request duration.
func (a *client) analyze(c *runpod.Client, opt clap.Options, file, dest string, ready int64) error {
	f, err := os.Open(file)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 330*time.Second)
	defer cancel()
	start := time.Now()
	result, err := c.Upload(ctx, f, info.Size(), opt)
	if err != nil {
		return err
	}
	s := sample{Track: filepath.Base(file), ReadyMS: ready, TotalMS: time.Since(start).Milliseconds(), Result: result}
	if result.Device != "cuda" || len(result.Embedding) != 512 || result.DurationSeconds <= 0 || len(result.Tags) != len(opt.Dictionaries) {
		return errors.New("expected CUDA, a 512-dimensional embedding and all tag groups")
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	if err = os.WriteFile(dest, data, 0600); err != nil {
		return err
	}
	fmt.Printf("%s: %.1fs audio, %d ms CLAP, %d ms total\n", s.Track, result.DurationSeconds, result.ElapsedMS, s.TotalMS)
	for _, group := range []string{"genres", "moods", "instruments"} {
		fmt.Print(group)
		for _, tag := range result.Tags[group][:min(3, len(result.Tags[group]))] {
			fmt.Printf(" %s %.3f", tag.Label, tag.Score)
		}
		fmt.Println()
	}
	return nil
}

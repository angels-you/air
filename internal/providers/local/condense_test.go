package local

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	condense "github.com/angels-you/air/services/condense/client"
)

// condenseAnswer is an answer in the shape of the service (written for
// the test, not recorded): a 200 s track with a chorus that sounds three
// times and a verse that sounds twice, 100 s kept.
const condenseAnswer = `{
 "engine": "condense", "version": "1.0.0", "elapsed_ms": 4210,
 "duration": 200, "condensed_seconds": 100, "ratio": 0.5, "tempo": 120.5, "block_seconds": 10, "threshold": 0.8,
 "segments": [
  {"start": 0, "end": 40, "group": 1, "rank": 2, "repeats": 2, "covers": 80},
  {"start": 60, "end": 90, "group": 2, "rank": 1, "repeats": 3, "covers": 90},
  {"start": 120, "end": 150, "group": 3, "rank": 3, "repeats": 1, "covers": 30}
 ],
 "groups": [
  {"id": 1, "repeats": 2, "seconds": 80, "similarity": 0.91, "members": [{"start": 0, "end": 40}, {"start": 150, "end": 190}]},
  {"id": 2, "repeats": 3, "seconds": 90, "similarity": 0.95, "members": [{"start": 40, "end": 60}, {"start": 60, "end": 90}, {"start": 90, "end": 120}]},
  {"id": 3, "repeats": 1, "seconds": 30, "similarity": 1, "members": [{"start": 120, "end": 150}]}
 ],
 "warnings": []
}`

// condenseDecoded decodes an answer the way the client does.
func condenseDecoded(t *testing.T, body string) *condense.Result {
	t.Helper()

	var r condense.Result
	if err := json.Unmarshal([]byte(body), &r); err != nil {
		t.Fatal(err)
	}

	return &r
}

// fakeFFmpegs are the scripts of fakeFFmpeg by test: one per test, a new
// executable is slow to start the first time.
var fakeFFmpegs sync.Map

// fakeFFmpeg stands in for ffmpeg: it writes its arguments into the file
// it was asked to make, so a test reads how the file was cut.
func fakeFFmpeg(t *testing.T) string {
	t.Helper()

	if path, ok := fakeFFmpegs.Load(t.Name()); ok {
		return path.(string)
	}

	path := filepath.Join(t.TempDir(), "ffmpeg")
	script := "#!/bin/sh\nfor last; do :; done\nprintf '%s\\n' \"$@\" > \"$last\"\n"
	if err := os.WriteFile(path, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}

	fakeFFmpegs.Store(t.Name(), path)
	t.Cleanup(func() { fakeFFmpegs.Delete(t.Name()) })

	return path
}

// condensedJob is a job of a track of duration seconds with a Preparer
// (fakeFFmpeg) and the result r of the condense provider, nil: none.
func condensedJob(t *testing.T, duration float64, r *models.ProviderResult) *providers.Request {
	t.Helper()

	probe := &audio.Probe{Duration: duration}
	req := &providers.Request{
		Options: models.DefaultOptions(),
		Probe:   probe,
		SHA256:  "sha",
		Dir:     t.TempDir(),
		Results: providers.NewResults(),
	}
	req.Prep = &audio.Preparer{Tools: &audio.Tools{FFmpeg: fakeFFmpeg(t)}, Original: "/job/original.flac", Probe: probe, Dir: req.Dir, Context: context.Background()}

	if r != nil {
		req.Results.Put(r)
	}

	return req
}

// condensed200 is the result of the condense provider for condenseAnswer
// with these readers.
func condensed200(t *testing.T, readers ...string) *models.ProviderResult {
	t.Helper()

	out := condenseOutput(condenseDecoded(t, condenseAnswer), CondenseConfig{Providers: readers})
	return &models.ProviderResult{Provider: providers.Condense, Status: models.StatusComplete, Out: &models.Outputs{Cut: out.Cut}}
}

// kept200 are the parts condenseAnswer keeps.
var kept200 = []models.AnalyzedSegment{
	{Start: 0, End: 40, Label: "condensed"},
	{Start: 60, End: 90, Label: "condensed"},
	{Start: 120, End: 150, Label: "condensed"},
}

// TestCondenseOutput maps an answer: the cut list with its readers, the
// numbers of the report and nothing the aggregation would take for a
// measure of the track.
func TestCondenseOutput(t *testing.T) {
	cfg := CondenseConfig{MaxSeconds: 75 * time.Second, Providers: []string{" CLAP ", "panns", ""}}
	out := condenseOutput(condenseDecoded(t, condenseAnswer), cfg)

	if out.Model != "condense" || out.Version != "1.0.0" || out.ElapsedMS != 4210 || out.AudioSeconds == nil || *out.AudioSeconds != 200 || out.Partial || len(out.Warnings) != 0 {
		t.Fatalf("output = %+v", out)
	}

	c := out.Cut
	if c == nil || c.Duration != 200 || c.Seconds != 100 || c.Ratio != 0.5 || c.MaxSeconds != 75 || !slices.Equal(c.Providers, []string{"clap", "panns"}) || len(c.Segments) != 3 {
		t.Fatalf("cut = %+v", c)
	}
	if s := c.Segments[1]; s != (models.CutSegment{Start: 60, End: 90, Group: 2, Rank: 1, Repeats: 3, Covers: 90}) {
		t.Fatalf("segment = %+v", s)
	}

	f := out.Features
	for k, want := range map[string]any{"duration": 200.0, "condensed_seconds": 100.0, "ratio": 0.5, "segments": 3, "groups": 3, "tempo": 120.5, "used": true} {
		if f[k] != want {
			t.Errorf("features[%s] = %v, want %v", k, f[k], want)
		}
	}

	// the tempo of the cuts is not the bpm of the report, the cut list no measure
	for _, k := range []string{"bpm", "key", "energy", "beats_count"} {
		if _, ok := f[k]; ok {
			t.Errorf("features[%s] would be read as a measure of the track", k)
		}
	}

	data := providers.Sanitize(dropLarge(out.Data))
	segments, _ := data["segments"].([]any)
	groups, _ := data["groups"].([]any)
	if len(segments) != 3 || segments[1].(map[string]any)["rank"] != 1 || len(groups) != 3 || len(groups[1].(map[string]any)["members"].([]any)) != 3 ||
		data["block_seconds"] != 10.0 || data["threshold"] != 0.8 || data["max_seconds"] != 75.0 || data["max_ratio"] != providers.CondenseMaxRatio {
		t.Fatalf("data = %v", data)
	}
	if _, err := json.Marshal(data); err != nil {
		t.Error(err)
	}

	// through the common result: the cut is typed, nothing else is
	r := &models.ProviderResult{}
	parse(r, out, providers.Condense, "sha", 0)
	if r.Out.Tags != nil || len(r.Out.Beats) != 0 || len(r.Out.Structure) != 0 || len(r.Out.Embeddings) != 0 || r.Out.Lyrics != nil {
		t.Errorf("out = %+v", r.Out)
	}
}

// TestCondenseOutputNothingToCut: a cut that keeps nearly everything is
// reported as not used; the ratio is counted from the segments.
func TestCondenseOutputNothingToCut(t *testing.T) {
	answer := `{"engine":"condense","version":"1.0.0","duration":200,"condensed_seconds":100,"ratio":0.5,"tempo":null,
	 "segments":[{"start":0,"end":185,"group":1,"rank":1,"repeats":1,"covers":185}],"groups":[],"warnings":["no repeats found"]}`

	out := condenseOutput(condenseDecoded(t, answer), CondenseConfig{Providers: CondenseReaders})
	if out.Cut.Ratio != 0.925 || out.Cut.Seconds != 185 || out.Features["used"] != false || out.Features["ratio"] != 0.925 {
		t.Fatalf("cut = %+v features = %v", out.Cut, out.Features)
	}
	if _, ok := out.Features["tempo"]; ok || len(out.Warnings) != 1 {
		t.Fatalf("features = %v warnings = %v", out.Features, out.Warnings)
	}
	if _, ok := out.Data["max_seconds"]; ok {
		t.Error("no limit is no max_seconds")
	}

	req := &providers.Request{Results: providers.NewResults()}
	req.Results.Put(&models.ProviderResult{Provider: providers.Condense, Status: models.StatusComplete, Out: &models.Outputs{Cut: out.Cut}})
	if providers.CutFor(req, "clap") != nil {
		t.Error("a cut that keeps 92% of the track is used")
	}
}

// TestCondenseService runs the provider against a fake service: the cut
// list, a short track that is never sent, a service that is down, a cut
// list that cannot be used and the error answers.
func TestCondenseService(t *testing.T) {
	status, body := 200, condenseAnswer
	ready := true

	var requests, analyses atomic.Int32
	var query string

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)

		switch r.URL.Path {
		case "/ready":
			if !ready {
				w.WriteHeader(503)
				io.WriteString(w, `{"error":{"code":"not_ready","message":"warming up"}}`)
				return
			}

			io.WriteString(w, `{"status":"ready","engine":"condense","version":"1.0.0"}`)
		case "/v1/condense":
			analyses.Add(1)
			query = r.URL.RawQuery

			if b, _ := io.ReadAll(r.Body); string(b) != "RIFF" || r.Header.Get("Content-Type") != "application/octet-stream" || r.Header.Get("Authorization") != "Bearer secret" {
				t.Errorf("upload = %q, authorization = %q", b, r.Header.Get("Authorization"))
			}

			w.WriteHeader(status)
			io.WriteString(w, body)
		default:
			t.Errorf("path = %s", r.URL.Path)
		}
	}))
	defer server.Close()

	path := filepath.Join(t.TempDir(), "audio_22050_mono.wav")
	if err := os.WriteFile(path, []byte("RIFF"), 0o600); err != nil {
		t.Fatal(err)
	}

	file := &audio.File{Path: path, Spec: audio.WAV22Mono, Duration: 200}
	ctx := context.Background()

	// service is a provider on the fake service with the prepared file
	service := func(cfg CondenseConfig) *Service {
		cfg.ServiceConfig = ServiceConfig{Enabled: true, URL: server.URL, APIKey: "secret", Timeout: 10 * time.Second}

		a := NewCondense(cfg)
		a.input = func(context.Context, *providers.Request, *Service) (*audio.File, string, error) {
			return file, "original", nil
		}

		return a
	}

	// job is a job of a track of seconds
	job := func(seconds float64) *providers.Request {
		return &providers.Request{Probe: &audio.Probe{Duration: seconds}, Results: providers.NewResults()}
	}

	a := service(CondenseConfig{MinDuration: 90 * time.Second, BlockSeconds: 8, Threshold: 0.75, MinKeepSeconds: 45, MaxSeconds: time.Minute, Providers: []string{"clap", "panns"}})
	if a.Name() != "condense" || a.spec.Name() != audio.WAV22Mono.Name() || a.Check() != nil || !slices.Equal(a.Capabilities(), []models.Capability{models.CapabilityCondense}) {
		t.Fatalf("service = %+v", a)
	}
	if info := a.Info(); info.Kind != models.KindLocal || !info.Free || len(info.After) != 0 || info.Timeout != 10*time.Second {
		t.Fatalf("info = %+v", info)
	}

	// the cut list of a track
	r, err := a.Analyze(ctx, job(200))
	if err != nil {
		t.Fatal(err)
	}

	c := r.Out.Cut
	if r.Status != models.StatusComplete || c == nil || len(c.Segments) != 3 || c.Ratio != 0.5 || c.MaxSeconds != 60 || !slices.Equal(c.Providers, []string{"clap", "panns"}) ||
		*r.AudioSeconds != 200 || r.Features["condensed_seconds"] != 100.0 || len(r.Data["segments"].([]any)) != 3 {
		t.Fatalf("result = %+v cut = %+v", r, c)
	}
	if len(r.Segments) != 1 || r.Segments[0] != (models.AnalyzedSegment{Start: 0, End: 200, Label: "full"}) {
		t.Fatalf("analyzed = %+v", r.Segments)
	}
	if query != "block_seconds=8&min_keep_seconds=45&threshold=0.75" {
		t.Errorf("query = %q", query)
	}

	// the options of the service are its own when they are not set
	if _, err := service(CondenseConfig{}).Analyze(ctx, job(200)); err != nil || query != "" {
		t.Errorf("query = %q, err = %v", query, err)
	}

	// a short track: skipped, and the service never hears of it
	b := service(CondenseConfig{MinDuration: 90 * time.Second})
	before := requests.Load()

	r, err = b.Analyze(ctx, job(89.9))
	if err != nil || r.Status != models.StatusSkipped || r.Error == nil || r.Error.Code != models.CodeTooShort || !strings.Contains(r.Error.Message, "CONDENSE_MIN_DURATION") || r.Out != nil {
		t.Fatalf("short track: %+v %v", r, err)
	}
	if n := requests.Load() - before; n != 0 {
		t.Errorf("%d requests for a short track", n)
	}

	// exactly the limit, an unknown duration and no limit are condensed
	for name, x := range map[string]struct {
		service *Service
		seconds float64
	}{"at the limit": {b, 90}, "unknown duration": {b, 0}, "no limit": {service(CondenseConfig{}), 20}} {
		if r, err := x.service.Analyze(ctx, job(x.seconds)); err != nil || r.Status != models.StatusComplete {
			t.Errorf("%s: %+v %v", name, r, err)
		}
	}

	// a cut list that cannot be used: a failure of the provider
	for name, bad := range map[string]string{
		"no segments":      `{"duration":200,"segments":[]}`,
		"no duration":      `{"segments":[{"start":0,"end":40,"rank":1}]}`,
		"outside":          `{"duration":200,"segments":[{"start":0,"end":240,"rank":1}]}`,
		"overlapping":      `{"duration":200,"segments":[{"start":0,"end":40,"rank":1},{"start":30,"end":60,"rank":2}]}`,
		"the same rank":    `{"duration":200,"segments":[{"start":0,"end":40,"rank":1},{"start":50,"end":60,"rank":1}]}`,
		"not a cut list":   `[1, 2, 3]`,
		"not json at all":  `<html>`,
		"an empty segment": `{"duration":200,"segments":[{"start":40,"end":40,"rank":1}]}`,
	} {
		status, body = 200, bad

		r, err := a.Analyze(ctx, job(200))

		var perr *models.ProviderError
		if r != nil || !errors.As(err, &perr) || perr.Code != models.CodeBadResponse || perr.Retryable {
			t.Errorf("%s: result %+v, err = %v", name, r, err)
		}
	}

	// error answers: a failure, but a track too short for the service is skipped
	for _, c := range []struct {
		status int
		body   string
		code   string
	}{
		{422, `{"error":{"code":"invalid_audio","message":"unable to decode audio"}}`, models.CodeInvalidAudio},
		{429, `{"error":{"code":"busy","message":"busy"}}`, models.CodeRateLimited},
		{504, `{"error":{"code":"timeout","message":"analysis timed out"}}`, models.CodeTimeout},
		{500, `oops`, models.CodeInternal},
	} {
		status, body = c.status, c.body

		_, err := a.Analyze(ctx, job(200))

		var perr *models.ProviderError
		if !errors.As(err, &perr) || perr.Code != c.code {
			t.Errorf("%d %s: err = %v, want %s", c.status, c.body, err, c.code)
		}
	}

	status, body = 422, `{"error":{"code":"too_short","message":"audio is shorter than 30 seconds"}}`
	if r, err := a.Analyze(ctx, job(200)); err != nil || r.Status != models.StatusSkipped || r.Error.Code != models.CodeTooShort {
		t.Errorf("too short for the service: %+v %v", r, err)
	}

	status, body = 503, `{"error":{"code":"not_ready","message":"warming up"}}`
	if r, err := a.Analyze(ctx, job(200)); err != nil || r.Status != models.StatusUnavailable || r.Error.Code != models.CodeModelUnavailable {
		t.Errorf("not ready at the request: %+v %v", r, err)
	}

	// warming up: unavailable without an analysis
	ready = false
	before = analyses.Load()

	warming := service(CondenseConfig{})
	if r, err := warming.Analyze(ctx, job(200)); err != nil || r.Status != models.StatusUnavailable || r.Error.Code != models.CodeModelUnavailable || analyses.Load() != before {
		t.Errorf("warming up: %+v %v", r, err)
	}

	// a cancelled job is not a provider failure
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := a.run(cctx, job(200), file); !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v", err)
	}

	// the service is gone: unavailable, never a failure
	server.Close()

	gone := service(CondenseConfig{})
	if r, err := gone.Analyze(ctx, job(200)); err != nil || r.Status != models.StatusUnavailable || r.Out != nil {
		t.Errorf("service down: %+v %v", r, err)
	}

	var perr *models.ProviderError
	if _, err := gone.run(ctx, job(200), file); !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable || !perr.Retryable {
		t.Errorf("err = %v", err)
	}
}

// TestCondenseReaders: the providers that describe the sound of a track
// wait for the condense provider and read its version; with the vector of
// every window asked for they read the whole track, as the others do.
func TestCondenseReaders(t *testing.T) {
	cfg := ServiceConfig{Enabled: true, URL: "http://127.0.0.1:1"}

	cases := []struct {
		service   *Service
		condensed bool
		after     []string
	}{
		{NewCLAP(CLAPConfig{ServiceConfig: cfg}), true, []string{"condense"}},
		{NewCLAP(CLAPConfig{ServiceConfig: cfg, ReturnSegments: true}), false, nil},
		{NewMERTWith(MERTConfig{ServiceConfig: cfg}), true, []string{"condense"}},
		{NewMERTWith(MERTConfig{ServiceConfig: cfg, ReturnSegments: true}), false, nil},
		{NewMuQWith(MuQConfig{ServiceConfig: cfg}), true, []string{"condense"}},
		{NewMuQWith(MuQConfig{ServiceConfig: cfg, ReturnSegments: true}), false, nil},
		{NewMusiCNN(cfg), true, []string{"condense"}},
		{NewPANNs(cfg), true, []string{"condense"}},
		{NewWhisper(WhisperConfig{ServiceConfig: cfg}), true, []string{"demucs", "essentia", "condense"}},
		{NewWhisper(WhisperConfig{ServiceConfig: cfg, Mode: WhisperTranscribe}), false, []string{"demucs"}},

		// measures and everything with times of its own: the whole track
		{NewLibrosa(cfg), false, nil},
		{NewEssentia(cfg), false, nil},
		{NewBasicPitch(cfg), false, nil},
		{NewSongFormer(cfg), false, nil},
		{NewDemucs(cfg), false, nil},
		{NewAllInOne(cfg), false, []string{"demucs"}},
		{NewCondense(CondenseConfig{ServiceConfig: cfg}), false, nil},
	}

	// every provider is a reader for the configuration: only its own wiring decides
	var readers []string
	for _, c := range cases {
		readers = append(readers, c.service.Name())
	}

	ctx := context.Background()
	for _, c := range cases {
		a := c.service
		if !slices.Equal(a.Info().After, c.after) {
			t.Errorf("%s: after %v, want %v", a.Name(), a.Info().After, c.after)
		}

		input := a.input
		if input == nil {
			input = original
		}

		f, _, err := input(ctx, condensedJob(t, 200, condensed200(t, readers...)), a)
		if err != nil || f.Condensed() != c.condensed {
			t.Errorf("%s: condensed %v, want %v (%v)", a.Name(), f.Condensed(), c.condensed, err)
			continue
		}

		if c.condensed && (f.Duration != 100 || f.Spec.SampleRate != a.spec.SampleRate || f.Spec.Channels != a.spec.Channels || len(f.Keep) != 3) {
			t.Errorf("%s: file %+v", a.Name(), f)
		}
	}

	if !slices.Equal(CondenseReaders, []string{"clap", "mert", "muq", "musicnn", "panns", "whisper", "openai_audio", "gemini", "qwen", "qwen_local"}) {
		t.Errorf("readers = %v", CondenseReaders)
	}
}

// TestCondensedInput runs a reader through Analyze: with a cut for it the
// model gets the condensed file and the result says which parts of the
// track that was; in every other case the result is the one of a job
// without the condense provider.
func TestCondensedInput(t *testing.T) {
	yes := true
	vector := models.Embedding{Type: models.EmbeddingAudio, Model: "m", Dimensions: 2, Normalized: &yes, Aggregation: "mean_pooling", Vector: []float32{1, 0}}

	var sent *audio.File
	reader := func() *Service {
		return &Service{
			name: "panns", cfg: ServiceConfig{Enabled: true}, spec: audio.WAV32Mono,
			after: []string{providers.Condense}, input: condensed,
			ping: func(context.Context) error { return nil },
			run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
				sent = f
				return &Output{Model: "m", Embeddings: []models.Embedding{vector}}, nil
			},
		}
	}

	failed := condensed200(t, "panns")
	failed.Status = models.StatusFailed

	nothing := condensed200(t, "panns")
	nothing.Out.Cut.Ratio = 0.95

	capped := condensed200(t, "panns")
	capped.Out.Cut.MaxSeconds = 60

	full := []models.AnalyzedSegment{{Start: 0, End: 200, Label: "full"}}

	cases := []struct {
		name     string
		condense *models.ProviderResult
		segments []models.AnalyzedSegment
		seconds  float64
	}{
		{"a cut for the reader", condensed200(t, "clap", "panns"), kept200, 100},
		{"a cut within the configured limit", capped, []models.AnalyzedSegment{{Start: 0, End: 30, Label: "condensed"}, {Start: 60, End: 90, Label: "condensed"}}, 60},
		{"no condense provider", nil, full, 200},
		{"a failed one", failed, full, 200},
		{"a skipped one", providers.Skip(reader(), models.StatusSkipped, models.CodeTooShort, "short"), full, 200},
		{"an unavailable one", providers.Skip(reader(), models.StatusUnavailable, models.CodeModelUnavailable, "down"), full, 200},
		{"nothing worth cutting", nothing, full, 200},
		{"not a reader", condensed200(t, "clap"), full, 200},
	}

	for _, c := range cases {
		if c.condense != nil {
			c.condense.Provider = providers.Condense
		}

		req := condensedJob(t, 200, c.condense)
		sent = nil

		r, err := reader().Analyze(context.Background(), req)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}

		condensed := c.seconds != 200
		if r.Status != models.StatusComplete || !slices.Equal(r.Segments, c.segments) || *r.AudioSeconds != c.seconds || r.Usage.AudioSeconds != c.seconds || len(r.Warnings) != 0 {
			t.Errorf("%s: %+v", c.name, r)
		}
		if sent == nil || sent.Condensed() != condensed || sent.Duration != c.seconds {
			t.Errorf("%s: sent %+v", c.name, sent)
			continue
		}

		// what ffmpeg was asked for: a joined cut, or the plain file as before
		args, _ := os.ReadFile(sent.Path)
		name := filepath.Base(sent.Path)
		if condensed != strings.Contains(string(args), "-filter_complex") || condensed != strings.Contains(name, "_condensed_") || (!condensed && name != "audio_32000_mono.wav") {
			t.Errorf("%s: file %s args %q", c.name, name, args)
		}

		// the vector says what the model heard
		e := r.Out.Embeddings
		want := ""
		if condensed {
			want = models.InputCondensed
		}
		if len(e) != 1 || e[0].Input != want || e[0].SourceHash != "sha" || e[0].Provider != "panns" {
			t.Errorf("%s: embeddings %+v", c.name, e)
		}
	}
}

// TestTrackTimes: the times of a result of a condensed file become times
// of the track; what lies across a cut is dropped, never guessed.
func TestTrackTimes(t *testing.T) {
	// 0-30 of the file is 10-40 of the track, 30-50 is 100-120
	f := &audio.File{Duration: 50, Keep: []audio.Range{{Start: 10, End: 40}, {Start: 100, End: 120}}}

	r := &models.ProviderResult{}
	out := r.Ensure()
	out.Beats = []float64{0, 29.5, 30, 49}
	out.Downbeats = []float64{12}
	out.Structure = []models.Section{{Start: 0, End: 30, Label: "verse"}, {Start: 25, End: 35, Label: "bridge"}, {Start: 30, End: 50, Label: "chorus"}}
	out.Embeddings = []models.Embedding{
		{Type: models.EmbeddingAudio},
		{Type: models.EmbeddingAudioSegments, Segment: &models.AnalyzedSegment{Start: 10, End: 20}},
		{Type: models.EmbeddingAudioSegments, Segment: &models.AnalyzedSegment{Start: 20, End: 40}},
		{Type: models.EmbeddingAudioSegments, Segment: &models.AnalyzedSegment{Start: 40, End: 50}},
	}
	out.Lyrics = &models.Lyrics{Segments: []models.LyricsSegment{{Start: 28, End: 32, Text: "a line", Words: []models.LyricsWord{{Start: 28, End: 29, Word: "a"}, {Start: 31, End: 32, Word: "line"}}}}}

	trackTimes(r, f)

	if !slices.Equal(out.Beats, []float64{10, 39.5, 100, 119}) || !slices.Equal(out.Downbeats, []float64{22}) {
		t.Errorf("beats = %v %v", out.Beats, out.Downbeats)
	}
	if len(out.Structure) != 2 || out.Structure[0].Start != 10 || out.Structure[0].End != 40 || out.Structure[1].Start != 100 || out.Structure[1].End != 120 || out.Structure[1].Label != "chorus" {
		t.Errorf("structure = %+v", out.Structure)
	}

	e := out.Embeddings
	if len(e) != 3 || e[0].Segment != nil || *e[1].Segment != (models.AnalyzedSegment{Start: 20, End: 30}) || *e[2].Segment != (models.AnalyzedSegment{Start: 110, End: 120}) {
		t.Fatalf("embeddings = %+v", e)
	}
	for _, x := range e {
		if x.Input != models.InputCondensed {
			t.Errorf("input = %q", x.Input)
		}
	}

	// a line keeps its words; its start and end are where they sounded
	l := out.Lyrics.Segments[0]
	if l.Start != 38 || l.End != 102 || l.Text != "a line" || l.Words[0].Start != 38 || l.Words[0].End != 39 || l.Words[1].Start != 101 || l.Words[1].End != 102 {
		t.Errorf("lyrics = %+v", l)
	}

	if len(r.Warnings) != 1 || !strings.Contains(r.Warnings[0], "2 timed results across a cut") {
		t.Errorf("warnings = %v", r.Warnings)
	}

	// items of data: one per part of the track
	list := []any{
		map[string]any{"start": 0.0, "end": 30.0, "language": "ru"},
		map[string]any{"start": 20.0, "end": 50.0, "language": "en"},
		map[string]any{"start": "x", "end": 1.0},
	}

	got := trackSpans(list, f)
	want := []any{
		map[string]any{"start": 10.0, "end": 40.0, "language": "ru"},
		map[string]any{"start": 30.0, "end": 40.0, "language": "en"},
		map[string]any{"start": 100.0, "end": 120.0, "language": "en"},
	}
	if a, _ := json.Marshal(got); len(got) != 3 || string(a) != string(mustJSON(t, want)) {
		t.Errorf("spans = %s", a)
	}
	if list[0].(map[string]any)["start"] != 0.0 {
		t.Error("the list of the caller was changed")
	}
}

// mustJSON is v as JSON.
func mustJSON(t *testing.T, v any) []byte {
	t.Helper()

	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}

	return b
}

// TestWhisperLanguageCondensed: the language mode reads the condensed
// version, of the vocals stem when there is one, and reports its windows
// in seconds of the track; the transcribe mode never does.
func TestWhisperLanguageCondensed(t *testing.T) {
	var uploads []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/readyz":
			io.WriteString(w, `{"status":"ready","model":"base","device":"cpu","compute_type":"int8"}`)
		case "/v1/language":
			body, _ := io.ReadAll(r.Body)
			uploads = append(uploads, string(body))
			io.WriteString(w, whisperLanguageAnswer)
		case "/v1/transcribe":
			body, _ := io.ReadAll(r.Body)
			uploads = append(uploads, string(body))
			io.WriteString(w, whisperAnswer)
		default:
			t.Errorf("request: %s %s", r.Method, r.URL.Path)
		}
	}))
	defer srv.Close()

	// a 400 s track: 0-130 and 200-400 are kept, 330 s
	cut := func(readers ...string) *models.ProviderResult {
		return &models.ProviderResult{Provider: providers.Condense, Status: models.StatusComplete, Out: &models.Outputs{Cut: &models.CutList{
			Duration: 400, Seconds: 330, Ratio: 0.825, Providers: readers,
			Segments: []models.CutSegment{{Start: 0, End: 130, Rank: 1}, {Start: 200, End: 400, Rank: 2}},
		}}}
	}

	ctx := context.Background()
	cfg := WhisperConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL}, VocalsOnly: true}

	// the windows of the answer are 270-300, 240-270 and 120-150 of the file
	req := condensedJob(t, 400, cut("whisper"))
	r, err := NewWhisper(cfg).Analyze(ctx, req)
	if err != nil {
		t.Fatal(err)
	}

	if r.Status != models.StatusComplete || r.Out.Lyrics == nil || r.Out.Lyrics.Language != "ru" || r.Out.Lyrics.Source != "original" || *r.AudioSeconds != 90 || r.Features["language_windows"] != 3 {
		t.Fatalf("result: %+v lyrics %+v", r, r.Out.Lyrics)
	}
	if !slices.Equal(r.Segments, []models.AnalyzedSegment{{Start: 0, End: 130, Label: "condensed"}, {Start: 200, End: 400, Label: "condensed"}}) {
		t.Fatalf("analyzed: %+v", r.Segments)
	}

	var spans [][2]float64
	for _, w := range r.Data["windows"].([]any) {
		m := w.(map[string]any)
		if m["language"] != "ru" {
			t.Errorf("window: %+v", m)
		}
		spans = append(spans, [2]float64{m["start"].(float64), m["end"].(float64)})
	}
	if !slices.Equal(spans, [][2]float64{{340, 370}, {310, 340}, {120, 130}, {200, 220}}) {
		t.Fatalf("windows of the track: %v", spans)
	}
	if len(uploads) != 1 || !strings.Contains(uploads[0], "-filter_complex") || !strings.Contains(uploads[0], "/job/original.flac") {
		t.Fatalf("upload: %q", uploads)
	}

	// the vocals stem of demucs is cut by the same list
	uploads = nil
	req = condensedJob(t, 400, cut("whisper"))
	demucs := &models.ProviderResult{Provider: "demucs", Status: models.StatusComplete, Features: map[string]any{"vocals_detected": true}}
	demucs.Ensure().Artifacts = map[string]string{"vocals": "/job/stems/vocals.wav"}
	req.Results.Put(demucs)

	r, err = NewWhisper(cfg).Analyze(ctx, req)
	if err != nil || r.Out.Lyrics.Source != "vocals" || len(r.Segments) != 2 || len(uploads) != 1 || !strings.Contains(uploads[0], "-filter_complex") || !strings.Contains(uploads[0], "/job/stems/vocals.wav") {
		t.Fatalf("stem: %+v %v upload %q", r, err, uploads)
	}

	// not a reader: the whole file, the windows as the service gave them
	uploads = nil
	r, err = NewWhisper(cfg).Analyze(ctx, condensedJob(t, 400, cut("clap")))
	if err != nil || len(r.Segments) != 1 || r.Segments[0].Label != "full" || strings.Contains(uploads[0], "-filter_complex") {
		t.Fatalf("not a reader: %+v %v upload %q", r, err, uploads)
	}
	if w := r.Data["windows"].([]any)[0].(map[string]any); len(r.Data["windows"].([]any)) != 3 || w["start"] != 270.0 || w["end"] != 300.0 {
		t.Fatalf("windows: %+v", r.Data["windows"])
	}

	// lyrics are every line: the transcribe mode reads the whole track
	uploads = nil
	cfg.Mode = WhisperTranscribe
	r, err = NewWhisper(cfg).Analyze(ctx, condensedJob(t, 400, cut("whisper")))
	if err != nil || len(r.Segments) != 1 || r.Segments[0] != (models.AnalyzedSegment{Start: 0, End: 400, Label: "full"}) || strings.Contains(uploads[0], "-filter_complex") {
		t.Fatalf("transcribe: %+v %v upload %q", r, err, uploads)
	}
	if l := r.Out.Lyrics; l == nil || len(l.Segments) != 2 || l.Segments[0].Start != 109.62 {
		t.Fatalf("lyrics: %+v", l)
	}
}

// TestPANNsCondensed: the timeline of a condensed file is not a timeline
// of the track and is left out; everything else stays.
func TestPANNsCondensed(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/readyz" {
			io.WriteString(w, `{"status":"ready","model":"Cnn14_mAP=0.431"}`)
			return
		}

		io.WriteString(w, pannsFixture)
	}))
	defer srv.Close()

	a := NewPANNs(ServiceConfig{Enabled: true, URL: srv.URL, Timeout: 10 * time.Second})
	ctx := context.Background()

	r, err := a.Analyze(ctx, condensedJob(t, 200, condensed200(t, "panns")))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := r.Data["timeline"]; ok || !slices.Equal(r.Segments, kept200) || len(r.Out.Embeddings) != 1 || r.Out.Embeddings[0].Input != models.InputCondensed || r.Out.Tags.Empty() || r.Features["singing_windows_ratio"] == nil {
		t.Fatalf("condensed: data %v segments %v", r.Data["timeline"], r.Segments)
	}

	// without a cut: the result of before, the timeline included
	r, err = a.Analyze(ctx, condensedJob(t, 200, nil))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := r.Data["timeline"]; !ok || len(r.Segments) != 1 || r.Segments[0].Label != "full" || r.Out.Embeddings[0].Input != "" {
		t.Fatalf("original: data %v segments %v", r.Data["timeline"], r.Segments)
	}
}

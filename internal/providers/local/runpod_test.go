package local

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/angels-you/air/internal/pricing"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/runpod"
	"github.com/angels-you/air/models"
	allinone "github.com/angels-you/air/services/allinone/client"
	clap "github.com/angels-you/air/services/clap/client"
)

type runpodWorker struct {
	t               *testing.T
	info            clap.Info
	answer          *clap.Result
	bundle          *runpod.Bundle
	probes, uploads int
	status          int
}

// service creates a simulated GPU with a real model response and all dictionaries.
func (a *runpodWorker) service() *Service {
	a.answer = clapResult(a.t)
	a.answer.Device = "cuda"
	a.info = a.answer.Info
	a.status = http.StatusOK
	cfg := CLAPConfig{
		ServiceConfig: ServiceConfig{Enabled: true, Device: "runpod", Model: a.info.Model},
		Checkpoint:    a.info.Revision, PromptsDir: "../../../prompts",
		SegmentSeconds: 10, SegmentOverlap: 2,
		Runpod: runpod.Config{Enabled: true, Endpoint: "abc", API: "test", Timeout: 5 * time.Minute},
	}
	return (&clapAdapter{cfg: cfg}).service(a)
}

// RoundTrip verifies the selected worker, the MP3 preparation and the request fields.
func (a *runpodWorker) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Scheme != "https" || r.URL.Host != "abc.api.runpod.ai" || r.Header.Get("Authorization") != "Bearer test" {
		a.t.Error("wrong endpoint or credentials")
	}
	var body any
	code := http.StatusOK
	switch r.Method + " " + r.URL.Path {
	case "GET /v1/info":
		a.probes++
		body = a.info
	case "POST /v1/analyze":
		a.uploads++
		defer r.Body.Close()
		f, h, err := r.FormFile("audio")
		if err != nil {
			return nil, err
		}
		defer f.Close()
		data, err := io.ReadAll(f)
		if err != nil {
			return nil, err
		}
		rate := "128k"
		if a.bundle != nil {
			rate = "192k"
		}
		if h.Filename != "audio.mp3" || !strings.Contains(string(data), "-map_metadata\n-1") || !strings.Contains(string(data), rate) {
			a.t.Error("audio is not a prepared MP3")
		}
		var opt clap.Options
		if json.Unmarshal([]byte(r.FormValue("options")), &opt) != nil || len(opt.Dictionaries) != 6 || opt.SegmentSeconds != 10 {
			a.t.Error("options missing")
		}
		code = a.status
		body = a.answer
		if a.bundle != nil {
			body = a.bundle
		}
		if code != 200 {
			body = "private gateway details"
		}
	default:
		a.t.Error("unexpected Runpod request")
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	return &http.Response{StatusCode: code, Body: io.NopCloser(strings.NewReader(string(raw)))}, nil
}

// TestRunpodBundle verifies one upload, model routing and removal of disabled outputs.
func TestRunpodBundle(t *testing.T) {
	w := &runpodWorker{t: t}
	w.service()
	w.info.Bundle = runpod.BundleVersion
	b := &runpod.Bundle{CLAP: *w.answer, Duration: w.answer.DurationSeconds, ElapsedMS: 2000}
	w.bundle = b
	b.Info.Info = w.info
	b.Info.AllInOne = "harmonix-all"
	b.Info.Whisper = "small"
	b.Demucs.Model = "htdemucs"
	share := 0.25
	b.Demucs.Energy = map[string]*float64{"drums": &share, "other": &share, "vocals": &share, "bass": &share}
	b.AllInOne.Segments = []allinone.Segment{{Label: "verse", Start: 0, End: 15}}
	b.Whisper.Task = "transcribe"
	b.Whisper.Available = true
	b.Whisper.Device = "cuda"
	b.Whisper.Text = "sample"
	cfg := CLAPConfig{ServiceConfig: ServiceConfig{Model: w.info.Model}, Checkpoint: w.info.Revision,
		PromptsDir: "../../../prompts", SegmentSeconds: 10, SegmentOverlap: 2,
		Runpod: runpod.Config{Enabled: true, Endpoint: "other", BundleEndpoint: "abc", API: "test", Timeout: time.Minute}}
	a := &bundleAdapter{clapAdapter: clapAdapter{cfg: cfg}}
	s := a.service(w)
	if s.Health(t.Context()) != nil || w.probes != 0 || s.Info().Free || !s.Info().SendsAudio || s.Info().Audio[0].Channels != 2 {
		t.Fatal("bundle config")
	}
	req := condensedJob(t, 200, nil)
	r, err := s.Analyze(t.Context(), req)
	if err != nil || w.uploads != 1 || r.Usage.Requests != 1 || len(r.Out.Structure) != 1 || r.State().Tags.Empty() ||
		r.Out.Lyrics == nil || r.Out.Lyrics.Source != "vocals" || r.Out.Lyrics.Model != "small" || len(r.Out.Embeddings) == 0 ||
		r.Features["vocals_energy_ratio"] != share {
		t.Fatal("missing model result", err)
	}
	out := a.output(b, models.Options{})
	if out.Data["lyrics"] != nil || out.Data["structure"] != nil || out.Features["section_shares"] != nil || len(out.Embeddings) > 0 {
		t.Fatal("disabled outputs returned")
	}
	w.info.Bundle = ""
	if _, err = s.Analyze(t.Context(), req); err == nil || w.uploads != 1 {
		t.Fatal("uploaded to a CLAP-only worker")
	}
	w.info.Bundle = runpod.BundleVersion
	w.status = 502
	r, err = s.Analyze(t.Context(), req)
	if err != nil || r.Status != models.StatusUnavailable || r.Error == nil || w.uploads != 2 || strings.Contains(r.Error.Message, "private gateway") {
		t.Fatal("replayed or disclosed failed request")
	}
}

// TestRunpodCLAP checks that health and a rejected budget never start a worker.
func TestRunpodCLAP(t *testing.T) {
	w := &runpodWorker{t: t}
	s := w.service()
	i := s.Info()
	if i.Kind != models.KindAPI || i.Free || !i.SendsAudio || i.Device != "gpu" || i.Timeout != 5*time.Minute || i.Audio[0].Codec != "mp3" || s.Health(t.Context()) != nil || w.probes != 0 {
		t.Fatal("invalid remote service")
	}
	price := 0.01
	table := &pricing.Table{Prices: []pricing.Price{{Provider: "clap", Model: "*", PerTrack: &price}}}
	runner := &providers.Runner{StrictBudget: true, Pricing: table}
	plan := &providers.Plan{Run: []*providers.Planned{{Provider: s, Info: i}}}
	for _, limit := range []float64{0.009, 0.01} {
		req := condensedJob(t, 200, nil)
		req.Job = &models.Job{JobID: "runpod-test"}
		r := runner.Run(t.Context(), req, plan, &pricing.Budget{Limit: limit}, providers.Deadlines{}, nil).Get("clap")
		if limit < price {
			if r.Error == nil || r.Error.Code != models.CodeBudgetExceeded || w.probes+w.uploads != 0 {
				t.Fatal("did not respect the budget", r.Error)
			}
			continue
		}
		if r.Status != models.StatusComplete || w.probes != 1 || w.uploads != 1 || r.Cost == nil || r.Cost.Amount != price || r.Usage.GPUSeconds <= 0 || r.Usage.Requests != 1 {
			t.Fatal("remote CLAP", r.Status, r.Error, w.probes, w.uploads)
		}
		tags := r.State().Tags
		if tags.Empty() || len(tags.Genres) == 0 || tags.Genres[0].ScoreType != clap.ScoreCosine || len(tags.Moods) == 0 || len(r.Out.Embeddings) == 0 || len(r.Out.Embeddings[0].Vector) != 512 {
			t.Fatal("missing tags or embedding")
		}
	}
}

// TestRunpodFailure prevents upload on a wrong model and replay after an HTTP error.
func TestRunpodFailure(t *testing.T) {
	w := &runpodWorker{t: t}
	s := w.service()
	w.info.Revision = "wrong"
	if _, err := s.Analyze(t.Context(), condensedJob(t, 200, nil)); err == nil || w.uploads != 0 {
		t.Fatal("wrong revision accepted")
	}
	w.info = w.answer.Info
	w.status = http.StatusBadGateway
	r, err := s.Analyze(t.Context(), condensedJob(t, 200, nil))
	if err != nil || w.uploads != 1 || r.Status != models.StatusUnavailable || r.Error == nil || strings.Contains(r.Error.Message, "private") {
		t.Fatal("invalid handling of a failed POST", err, w.uploads)
	}
}

package jobs

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"testing"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/pricing"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/local"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/models/section"
	structuremath "github.com/angels-you/air/services/structure-math"
)

// TestWaveformOnly checks that the normal job and parts need no media tools.
func TestWaveformOnly(t *testing.T) {
	p, temp := setup(t, "")
	p.Downloader, p.Tools = nil, nil
	p.Registry.Register(local.NewStructureMath(structuremath.Defaults()))
	res, sent := runParts(t, p, `{"job_id":"wave","id":"track","waveform":"AAAA","technical":{"duration":3600.12345},"options":{"profile":"custom","providers":["structure-math"]}}`)
	validResult(t, res)
	noJobFolders(t, temp)
	if res.Status != models.StatusComplete || res.ID != "track" || len(res.Providers) != 1 || len(res.Structure) != 7 || res.Structure[6].End != 3600.12345 {
		t.Fatalf("%s %+v %+v %+v", res.Status, res.Errors, res.Providers, res.Structure)
	}
	for _, s := range res.Structure {
		if s.Provider != models.StructureMath || s.Label != section.Silence || s.Confidence != nil {
			t.Fatal(s)
		}
	}
	checkStructurePart(t, res, sent)
}

// checkStructurePart compares the single async answer with the final report.
func checkStructurePart(t *testing.T, res *models.Result, sent []*models.Message) {
	t.Helper()
	n := 0
	for _, m := range sent {
		validPart(t, m)
		if m.Key == string(models.PartStruct) {
			n++
			if !reflect.DeepEqual(m.Body.(*models.ResultStruct).Structure, res.Structure) {
				t.Fatal("conflicting sections")
			}
		}
	}
	if n != 1 {
		t.Fatalf("sent %d structure parts", n)
	}
}

type primary struct {
	*local.StructureMath
	calls int
	mode  string
}

// Name replaces the actual SongFormer in a test plan.
func (a *primary) Name() string { return "songformer" }

// Info schedules the primary independently of the fallback.
func (a *primary) Info() providers.Info { return providers.Info{Kind: models.KindLocal, Free: true} }

// Analyze simulates a successful, empty or failed model answer.
func (a *primary) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	a.calls++
	r := providers.NewResult(a, models.StatusComplete)
	switch a.mode {
	case "error":
		return nil, errors.New("model failed")
	case "empty":
		return r, nil
	default:
		r.Ensure().Structure = []models.Section{{Start: 0, End: req.Duration(), Label: section.Chorus}}
		return r, nil
	}
}

// TestStructureRouting checks the cutoff before a primary call and mandatory inclusion.
func TestStructureRouting(t *testing.T) {
	p, _ := setup(t, "")
	math := local.NewStructureMath(structuremath.Defaults())
	model := &primary{StructureMath: math}
	p.Registry.Register(model)
	p.Registry.Register(math)
	job := &models.Job{JobID: "routing", URL: "https://example.org/file", Waveform: []byte{42}, Options: models.Options{
		Structure: true, Profile: "custom", Providers: []string{model.Name()}, Exclude: []string{math.Name()},
	}}
	plan, err := p.Registry.Plan(job, "")
	if err != nil || !plan.Has(math.Name()) || !math.Info().Required {
		t.Fatalf("%+v %v", plan, err)
	}
	for _, d := range []float64{30, 599, 600, 600.001, 601, 900, 3600} {
		model.calls = 0
		req := &providers.Request{Job: job, Options: job.Options, Probe: &audio.Probe{Duration: d}}
		results := p.Runner.Run(t.Context(), req, plan, &pricing.Budget{}, providers.Deadlines{}, nil)
		r := results.Get(math.Name())
		if d <= 600 {
			if r.Status != models.StatusSkipped || r.Attempts != 0 || model.calls != 1 || providers.Sections(req)[0].Label != section.Chorus {
				t.Fatalf("%v: primary should short-circuit waveform analysis, got %+v", d, r)
			}
		} else if r.Status != models.StatusComplete || r.Attempts != 1 || r.Out == nil || len(r.Out.Structure) == 0 {
			t.Fatalf("%v: expected one waveform analysis, got %+v", d, r)
		} else if model.calls != 0 || results.Get(model.Name()).Status != models.StatusSkipped {
			t.Fatalf("%v: expected primary to be skipped, got %d calls", d, model.calls)
		}
	}
	for _, step := range plan.Run {
		if step.Provider.Name() == math.Name() && !reflect.DeepEqual(step.Info.After, []string{providers.FFmpeg, models.SongFormer, models.StructureGPT}) {
			t.Fatalf("waveform analysis should wait for ffmpeg and preferred providers: %v", step.Info.After)
		}
	}
}

// TestStructureFallback checks the existing FFmpeg pass, error handling and publication.
func TestStructureFallback(t *testing.T) {
	src := files(t, map[string]string{"tone": sine(t, "6")})
	p, _ := setup(t, "")
	math := local.NewStructureMath(structuremath.Defaults())
	model := &primary{StructureMath: math}
	p.Registry.Register(model)
	p.Registry.Register(math)
	for _, mode := range []string{"success", "error", "empty"} {
		model.mode, model.calls = mode, 0
		r, sent := runParts(t, p, `{"job_id":"`+mode+`","url":"`+src.URL+`/tone","options":{"profile":"custom","providers":["songformer"],"summary":false}}`)
		validResult(t, r)
		checkStructurePart(t, r, sent)
		want := math.Name()
		status := models.StatusComplete
		if mode == "success" {
			want = model.Name()
			status = models.StatusSkipped
		}
		if state := r.Providers[math.Name()]; state == nil || state.Status != status {
			t.Fatalf("%s: unexpected waveform analysis: %+v", mode, state)
		}
		if model.calls != 1 || len(r.Structure) != 1 || r.Structure[0].Provider != want || r.Structure[0].Label == section.Silence {
			t.Fatalf("%s: %+v %+v %+v", mode, r.Structure, r.Providers, r.Errors)
		}
	}
	r := run(t, p, `{"job_id":"hidden","url":"`+src.URL+`/tone","options":{"profile":"technical","structure":false,"exclude":["structure-math"]}}`)
	if state := r.Providers[math.Name()]; state == nil || state.Status != models.StatusComplete || len(r.Structure) != 0 || r.Parts[string(models.PartStruct)].Status != models.StatusSkipped {
		t.Fatalf("expected mandatory analysis with hidden sections: %+v %+v", state, r.Structure)
	}
	r = run(t, p, `{"job_id":"none","url":"`+src.URL+`/tone","options":{"providers":["structure-math"],"technical":false,"summary":false}}`)
	if len(r.Structure) != 0 || r.Providers[math.Name()].Status != models.StatusFailed {
		t.Fatal("fabricated structure without waveform")
	}
}

// TestWaveformInput accepts the Go client's JSON and rejects incomplete standalone jobs.
func TestWaveformInput(t *testing.T) {
	p, _ := setup(t, "")
	p.Registry.Register(local.NewStructureMath(structuremath.Defaults()))
	d := 90.5
	j := &models.Job{JobID: "wave", ID: 32, Options: models.DefaultOptions(), Technical: &models.Technical{Duration: &d}, Waveform: []byte{32, 32, 32}}
	j.Options.Providers = []string{models.StructureMath}
	raw, err := json.Marshal(j)
	if err != nil {
		t.Fatal(err)
	}
	r := run(t, p, string(raw))
	if r.Status != models.StatusComplete || len(r.Structure) != 1 || r.Structure[0].End != d || r.Structure[0].Label != section.Unknown {
		t.Fatalf("%+v %+v", r.Errors, r.Structure)
	}
	for _, body := range []string{
		`{"job_id":"a","technical":{"duration":10},"options":{"providers":["structure-math"]}}`,
		`{"job_id":"b","waveform":"AAAA","technical":{"duration":0},"options":{"providers":["structure-math"]}}`,
		`{"job_id":"c","waveform":"AAAA","technical":{"duration":10},"options":{"providers":["structure-math","clap"]}}`,
		`{"job_id":"d","waveform":"AAAA","technical":{"duration":10},"options":{"structure":false,"providers":["structure-math"]}}`,
	} {
		r = run(t, p, body)
		if r.Status != models.StatusFailed || len(r.Errors) == 0 || r.Errors[0].Code != models.CodeInvalidJob || len(r.Structure) != 0 {
			t.Fatalf("%s: %+v", body, r)
		}
	}
}

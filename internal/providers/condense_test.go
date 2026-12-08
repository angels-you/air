package providers

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/pricing"
	"github.com/angels-you/air/models"
)

// cutters are the scripts of cutter by test: one per test, a new
// executable is slow to start the first time.
var cutters sync.Map

// cutter stands in for ffmpeg: it writes its arguments into the file it
// was asked to make, so a test reads how the file was cut without any
// audio. "broken" in the destination folder makes it fail.
func cutter(t *testing.T) string {
	t.Helper()

	if path, ok := cutters.Load(t.Name()); ok {
		return path.(string)
	}

	path := filepath.Join(t.TempDir(), "ffmpeg")
	script := "#!/bin/sh\nfor last; do :; done\ncase \"$last\" in *broken*) exit 1 ;; esac\nprintf '%s\\n' \"$@\" > \"$last\"\n"
	if err := os.WriteFile(path, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}

	cutters.Store(t.Name(), path)
	t.Cleanup(func() { cutters.Delete(t.Name()) })

	return path
}

// condenseJob is a 200 s job whose condense provider answered r.
func condenseJob(t *testing.T, dir string, r *models.ProviderResult) *Request {
	t.Helper()

	req := &Request{
		Probe:   &audio.Probe{Duration: 200},
		Results: NewResults(),
		Prep:    &audio.Preparer{Tools: &audio.Tools{FFmpeg: cutter(t)}, Original: "/job/original.flac", Probe: &audio.Probe{Duration: 200}, Dir: dir, Context: context.Background()},
	}
	if r != nil {
		req.Results.Put(r)
	}

	return req
}

// condenseResult is a result of the condense provider: verse 0-40
// (rank 2), chorus 60-90 (rank 1), bridge 120-150 (rank 3), 100 of 200 s.
func condenseResult(status models.Status, ratio float64, readers ...string) *models.ProviderResult {
	return &models.ProviderResult{Provider: Condense, Status: status, Out: &models.Outputs{Cut: &models.CutList{
		Duration: 200, Seconds: 200 * ratio, Ratio: ratio, Providers: readers,
		Segments: []models.CutSegment{{Start: 0, End: 40, Rank: 2}, {Start: 60, End: 90, Rank: 1}, {Start: 120, End: 150, Rank: 3}},
	}}}
}

// TestCutFor: a provider reads the condensed version only with a useful
// cut that removes enough and names it.
func TestCutFor(t *testing.T) {
	empty := condenseResult(models.StatusComplete, 0.5, "clap")
	empty.Out.Cut.Segments = nil

	cases := []struct {
		name   string
		result *models.ProviderResult
		reader string
		want   bool
	}{
		{"a cut for the reader", condenseResult(models.StatusComplete, 0.5, "clap", "panns"), "clap", true},
		{"a partial answer is an answer", condenseResult(models.StatusPartial, 0.5, "clap"), "clap", true},
		{"just under the limit", condenseResult(models.StatusComplete, 0.899, "clap"), "clap", true},
		{"no condense provider", nil, "clap", false},
		{"failed", condenseResult(models.StatusFailed, 0.5, "clap"), "clap", false},
		{"timed out", condenseResult(models.StatusTimeout, 0.5, "clap"), "clap", false},
		{"skipped: a short track", &models.ProviderResult{Provider: Condense, Status: models.StatusSkipped}, "clap", false},
		{"unavailable", &models.ProviderResult{Provider: Condense, Status: models.StatusUnavailable}, "clap", false},
		{"disabled", &models.ProviderResult{Provider: Condense, Status: models.StatusDisabled}, "clap", false},
		{"complete without a cut", &models.ProviderResult{Provider: Condense, Status: models.StatusComplete, Out: &models.Outputs{}}, "clap", false},
		{"no segments", empty, "clap", false},
		{"nothing worth cutting", condenseResult(models.StatusComplete, CondenseMaxRatio, "clap"), "clap", false},
		{"the whole track", condenseResult(models.StatusComplete, 1, "clap"), "clap", false},
		{"not a reader", condenseResult(models.StatusComplete, 0.5, "panns"), "clap", false},
		{"no readers", condenseResult(models.StatusComplete, 0.5), "clap", false},
	}

	for _, c := range cases {
		req := &Request{Results: NewResults()}
		if c.result != nil {
			req.Results.Put(c.result)
		}

		if got := CutFor(req, c.reader) != nil; got != c.want {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}

	if CutFor(nil, "clap") != nil || CutFor(&Request{}, "clap") != nil {
		t.Error("no job, no cut")
	}
}

// TestCondensed: the condensed file of a reader is the cut list within
// the smaller of its own limit and the configured one; a provider
// without a cut and a cut that cannot be made give nothing.
func TestCondensed(t *testing.T) {
	ctx := context.Background()
	spec := audio.Spec{Codec: "wav", SampleRate: 48000, Channels: 1}

	cases := []struct {
		name  string
		max   float64 // CONDENSE_MAX_SECONDS
		limit float64 // of the caller
		want  []audio.Range
	}{
		{"every part", 0, 0, []audio.Range{{Start: 0, End: 40}, {Start: 60, End: 90}, {Start: 120, End: 150}}},
		{"the limit of the caller", 0, 60, []audio.Range{{Start: 0, End: 30}, {Start: 60, End: 90}}},
		{"the limit of the configuration", 70, 0, []audio.Range{{Start: 0, End: 40}, {Start: 60, End: 90}}},
		{"the smaller of both", 30, 90, []audio.Range{{Start: 60, End: 90}}},
		{"the smaller of both, the caller", 90, 30, []audio.Range{{Start: 60, End: 90}}},
	}

	for _, c := range cases {
		r := condenseResult(models.StatusComplete, 0.5, "clap")
		r.Out.Cut.MaxSeconds = c.max
		req := condenseJob(t, t.TempDir(), r)

		// a window of the caller is not part of a condensed file
		s := spec
		s.Start, s.Duration = 30, 20

		f := Condensed(ctx, req, "clap", s, c.limit)
		if f == nil || !slices.Equal(f.Keep, c.want) || f.Duration != audio.Total(c.want) || f.Spec.Start != 0 || f.Spec.Duration != 0 {
			t.Errorf("%s: %+v, want %v", c.name, f, c.want)
			continue
		}

		args, _ := os.ReadFile(f.Path)
		if !strings.Contains(string(args), "-filter_complex\n") || !strings.Contains(string(args), "/job/original.flac") {
			t.Errorf("%s: args %q", c.name, args)
		}
	}

	// not a reader, no cut: nothing, and nothing was made
	req := condenseJob(t, t.TempDir(), condenseResult(models.StatusComplete, 0.5, "panns"))
	if f := Condensed(ctx, req, "clap", spec, 0); f != nil || len(req.Prep.Done()) != 0 {
		t.Errorf("not a reader: %+v", f)
	}
	if f := Condensed(ctx, condenseJob(t, t.TempDir(), nil), "clap", spec, 0); f != nil {
		t.Errorf("no cut: %+v", f)
	}

	// the cut list lies outside the track, or ffmpeg fails: nothing, never an error
	outside := condenseResult(models.StatusComplete, 0.5, "clap")
	outside.Out.Cut.Segments = []models.CutSegment{{Start: 300, End: 340, Rank: 1}}
	if f := Condensed(ctx, condenseJob(t, t.TempDir(), outside), "clap", spec, 0); f != nil {
		t.Errorf("outside the track: %+v", f)
	}

	broken := filepath.Join(t.TempDir(), "broken")
	if f := Condensed(ctx, condenseJob(t, broken, condenseResult(models.StatusComplete, 0.5, "clap")), "clap", spec, 0); f != nil {
		t.Errorf("a failed cut: %+v", f)
	}

	// a stem is cut from the stem
	stem := spec
	stem.Source, stem.Label = "/job/stems/vocals.wav", "vocals"
	f := Condensed(ctx, condenseJob(t, t.TempDir(), condenseResult(models.StatusComplete, 0.5, "clap")), "clap", stem, 0)
	if f == nil || !strings.HasPrefix(filepath.Base(f.Path), "vocals_48000_mono_condensed_100s_") {
		t.Fatalf("stem: %+v", f)
	}
	if args, _ := os.ReadFile(f.Path); !strings.Contains(string(args), "/job/stems/vocals.wav") || strings.Contains(string(args), "original.flac") {
		t.Errorf("stem args %q", args)
	}
}

// TestCondenseFirst: a reader of the condensed version starts after the
// condense provider when it is planned and has its cut; when it is not
// planned, or it failed, the reader runs without one.
func TestCondenseFirst(t *testing.T) {
	for _, mode := range []string{"planned", "failed", "absent"} {
		var saw bool
		reader := &fake{name: "clap", info: Info{Kind: models.KindLocal, Free: true, After: []string{Condense}}}
		reader.analyze = func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
			saw = CutFor(req, "clap") != nil
			return NewResult(reader, models.StatusComplete), nil
		}

		condense := &fake{name: Condense, info: localInfo(), analyze: func(ctx context.Context, req *Request) (*models.ProviderResult, error) {
			time.Sleep(60 * time.Millisecond)
			if mode == "failed" {
				return nil, errors.New("boom")
			}

			return condenseResult(models.StatusComplete, 0.5, "clap"), nil
		}}

		// the reader is first in the plan: only the dependency orders them
		plan := planOf(reader, condense)
		if mode == "absent" {
			plan = planOf(reader)
		}

		res := (&Runner{ProviderConcurrency: 4}).Run(context.Background(), request(), plan, &pricing.Budget{}, Deadlines{}, nil)

		if r := res.Get("clap"); r == nil || r.Status != models.StatusComplete || saw != (mode == "planned") {
			t.Errorf("%s: reader %+v saw the cut %v", mode, r, saw)
		}
	}
}

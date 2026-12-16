package structuremath

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"reflect"
	"testing"
	"time"

	"github.com/angels-you/air/models"
	"github.com/angels-you/air/models/section"
	"github.com/angels-you/air/services/structure"
)

// constant returns a uniform envelope at a given resolution.
func constant(n int, level float64) []float64 {
	data := make([]float64, n)
	for i := range data {
		data[i] = level
	}
	return data
}

// check verifies coverage, metadata and the shared wire format.
func check(t *testing.T, c Config, d float64, w []float64) []structure.Segment {
	t.Helper()
	start := time.Now()
	r, err := c.Analyze(t.Context(), d, w)
	if err != nil {
		t.Fatal(err)
	}
	if r.Duration != d || r.Provider != models.StructureMath || r.Device != "cpu" || r.Model != "ed-pelt" ||
		r.ProcessingMS < 0 || r.ProcessingMS > time.Since(start).Milliseconds() {
		t.Fatalf("invalid metadata %+v", r)
	}
	var at float64
	for _, s := range r.Segments {
		if s.Start != at || !(s.End > s.Start) || s.End-s.Start > c.MaxDuration.Seconds()+1e-9 ||
			!section.Type(s.Label).Valid() || s.Confidence != nil {
			t.Fatalf("at %g invalid segment %+v of %g", at, s, d)
		}
		at = s.End
	}
	if at != d {
		t.Fatalf("ended at %.16g, want %.16g", at, d)
	}
	b, err := json.Marshal(r)
	var decoded structure.Result
	if err != nil || bytes.Contains(b, []byte("confidence")) || !bytes.Contains(b, []byte(`"segments":[{"start":0,"end":`)) ||
		(r.ProcessingMS > 0) != bytes.Contains(b, []byte("processing_ms")) || json.Unmarshal(b, &decoded) != nil || !reflect.DeepEqual(*r, decoded) {
		t.Fatalf("wire: %s %v", b, err)
	}
	return r.Segments
}

// TestTransitions locates the same changes at several sample rates.
func TestTransitions(t *testing.T) {
	for _, n := range []int{60, 512, 1200} {
		w := constant(n, 0.1)
		for i := n / 3; i < 2*n/3; i++ {
			w[i] = 0.9
		}
		s := check(t, Defaults(), 120, w)
		if len(s) != 3 || math.Abs(s[0].End-40) > 3 || math.Abs(s[1].End-80) > 3 {
			t.Fatalf("n=%d %+v", n, s)
		}
	}
}

// TestPauseAndFades preserves short silence without inventing vocal labels.
func TestPauseAndFades(t *testing.T) {
	w := constant(1200, 0.6)
	for i := range 200 {
		w[i] = float64(i+1) * 0.003
		w[len(w)-1-i] = w[i]
	}
	clear(w[585:615])
	s := check(t, Defaults(), 120, w)
	found := false
	for _, v := range s {
		switch v.Label {
		case structure.Silence:
			found = v.Start == 58.5 && v.End == 61.5
		case structure.Unknown:
		default:
			t.Fatalf("unexpected label %v", v)
		}
	}
	if !found || !reflect.DeepEqual(s, check(t, Defaults(), 120, w)) {
		t.Fatal(s)
	}
}

// TestConstant covers silence, quiet music, sparse input and exact endpoints.
func TestConstant(t *testing.T) {
	for _, d := range []float64{0.023, 5, 590, 599, 600, 601, 750.512345, 900, 1180, 3600, 86400} {
		for _, v := range []float64{0, 1.0 / 255, 0.75} {
			label := structure.Unknown
			if v == 0 {
				label = structure.Silence
			}
			for _, n := range []int{1, 513} {
				s := check(t, Defaults(), d, constant(n, v))
				if len(s) != int(math.Ceil(d/590)) {
					t.Fatal(d, s)
				}
				for _, part := range s {
					if part.Label != label || math.Abs(part.End-part.Start-d/float64(len(s))) > 1e-8 {
						t.Fatal(d, part)
					}
				}
			}
		}
	}
}

// TestForcedCuts checks that a tempting trough cannot overrun the hard limit.
func TestForcedCuts(t *testing.T) {
	c := Defaults()
	c.MinDuration = 50 * time.Second
	c.MaxDuration = 60 * time.Second
	c.FeatureStep = 60 * time.Second
	c.SmoothWindow = time.Second
	w := constant(118, 0.8)
	w[54] = 0.1
	w[60] = 0.3
	s := check(t, c, 118, w)
	if len(s) != 2 || s[0].End != 60 {
		t.Fatal(s)
	}
	w[60] = 0.8
	s = check(t, c, 118, w)
	if s[0].End != 59 {
		t.Fatal(s)
	}
}

// TestInvalid rejects invalid durations, missing data and nonfinite amplitudes.
func TestInvalid(t *testing.T) {
	c := Defaults()
	for _, d := range []float64{0, -1, math.NaN(), math.Inf(1), math.MaxFloat64} {
		if r, err := c.Analyze(t.Context(), d, []float64{1}); err == nil || r != nil {
			t.Fatal(d, r)
		}
	}
	for _, w := range [][]float64{nil, {}, {-1}, {1.1}, {math.NaN()}, {math.Inf(-1)}} {
		if r, err := c.Analyze(t.Context(), 10, w); err == nil || r != nil {
			t.Fatal(w, r)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := c.Analyze(ctx, 10, []float64{1}); err != context.Canceled {
		t.Fatal(err)
	}
}

// benchmarkWave measures the full analysis of a varying envelope.
func benchmarkWave(b *testing.B, duration float64, n int) {
	w := make([]float64, n)
	for i := range w {
		w[i] = float64(36+int(float64(i)*duration/float64(n)/30)%3*61+i*17%32) / 255
	}
	c := Defaults()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := c.Analyze(b.Context(), duration, w); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkBee512 uses the default resolution of Bee.
func BenchmarkBee512(b *testing.B) { benchmarkWave(b, 210, 512) }

// BenchmarkR128 uses an envelope sampled every 100 ms.
func BenchmarkR128(b *testing.B) { benchmarkWave(b, 210, 2100) }

// BenchmarkHour checks the cost of long, dense inputs.
func BenchmarkHour(b *testing.B) { benchmarkWave(b, 3600, 36000) }

// TestRefinedLimit exercises a natural boundary moved beyond the hard limit.
func TestRefinedLimit(t *testing.T) {
	cfg := Defaults()
	cfg.MaxDuration = 60 * time.Second
	cfg.SmoothWindow = 100 * time.Millisecond
	w := constant(1200, 0.2)
	for i := 600; i < len(w); i++ {
		w[i] = 0.8
	}
	w[620] = 0.01
	s := check(t, cfg, 120, w)
	if len(s) != 3 || s[1].End != 62 {
		t.Fatalf("refined cuts: %+v", s)
	}
}

// TestMerge checks both neighbours and a short first interval.
func TestMerge(t *testing.T) {
	a := track{Config: Defaults(), step: 1, level: constant(70, 0.8)}
	copy(a.level, constant(30, 0.2))
	if got := a.merge([]int{0, 3, 30, 40, 70}); !reflect.DeepEqual(got, []int{0, 30, 70}) {
		t.Fatal(got)
	}
	copy(a.level, constant(40, 0.2))
	if got := a.merge([]int{0, 30, 40, 70}); !reflect.DeepEqual(got, []int{0, 40, 70}) {
		t.Fatal(got)
	}
}

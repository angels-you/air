package local

import (
	"os"
	"testing"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	structuremath "github.com/angels-you/air/services/structure-math"
)

// BenchmarkStructureMath measures the adapter on a real FFmpeg envelope.
// Prepare the fixture once, outside the timed loop.
func BenchmarkStructureMath(b *testing.B) {
	path := os.Getenv("AIR_BENCH_AUDIO")
	if path == "" {
		b.Skip("set AIR_BENCH_AUDIO to a local track")
	}
	tools := audio.Tools{FFmpeg: "ffmpeg", FFprobe: "ffprobe"}
	probe, err := tools.Probe(b.Context(), path)
	if err != nil {
		b.Fatal(err)
	}
	tech, err := tools.Measure(b.Context(), path, probe, b.TempDir())
	if err != nil {
		b.Fatal(err)
	}
	results := providers.NewResults()
	results.Put(&models.ProviderResult{Provider: providers.FFmpeg, Status: models.StatusComplete, Out: &models.Outputs{Technical: tech}})
	req := &providers.Request{Job: &models.Job{}, Results: results, Probe: probe}
	p := NewStructureMath(structuremath.Defaults())
	b.Logf("%.3f s, %d frames", probe.Duration, len(tech.Envelope))
	b.ReportAllocs()
	for b.Loop() {
		r, err := p.Analyze(b.Context(), req)
		if err != nil || r.Out == nil || len(r.Out.Structure) == 0 {
			b.Fatalf("no sections: %v", err)
		}
	}
}

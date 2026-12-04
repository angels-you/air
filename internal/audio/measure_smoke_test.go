package audio

import (
	"context"
	"os/exec"
	"path/filepath"
	"testing"
)

// TestMeasureTone measures a generated tone end to end with the real
// ffmpeg: every block of the technical analysis must be filled.
func TestMeasureTone(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg is not in PATH")
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "tone.wav")
	out, err := exec.Command("ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-ac", "2", path).CombinedOutput()
	if err != nil {
		t.Fatalf("%v %s", err, out)
	}

	tools := &Tools{FFmpeg: "ffmpeg", FFprobe: "ffprobe"}
	p, err := tools.Probe(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}

	tech, err := tools.Measure(context.Background(), path, p, dir)
	if err != nil {
		t.Fatal(err)
	}

	l, q := tech.Loudness, tech.Quality
	switch {
	case l == nil || l.IntegratedLUFS == nil || l.TruePeakDBTP == nil || l.SamplePeakDBFS == nil:
		t.Fatalf("loudness: %+v", l)
	case l.RMSDBFS == nil:
		t.Fatal("rms_dbfs not parsed from astats")
	case q == nil || q.DCOffset == nil || q.Clipping == nil || q.ClippedSamples == nil:
		t.Fatalf("quality: %+v", q)
	case *q.Clipping:
		t.Fatal("a -21 dBFS tone is not clipping")
	case q.StereoCorrelation == nil || *q.StereoCorrelation < 0.99:
		t.Fatalf("a mono tone on two channels correlates fully: %+v", q.StereoCorrelation)
	}
}

package multimodal

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/models/section"
)

// TestInstructionsCarryTheSchema: the audio models get the schema in the
// prompt, since they take no structured output parameter.
func TestInstructionsCarryTheSchema(t *testing.T) {
	kit, err := LoadKit("../../../prompts/audio_analysis.md", "../../../schemas/audio_analysis.json")
	if err != nil {
		t.Fatal(err)
	}

	text := kit.Instructions("de")
	for _, want := range []string{"language with code: de", `"required"`, `"lyrics_language"`, `"energy_level"`} {
		if !strings.Contains(text, want) {
			t.Fatalf("missing %s", want)
		}
	}

	if strings.Contains((&Kit{Prompt: "p"}).Instructions(""), "JSON Schema") {
		t.Fatal("no schema, no schema text")
	}
}

// TestClip: a reader of the condensed version sends the best ranked
// parts of the cut list within its limit; every other provider sends one
// window, as without the condense provider.
func TestClip(t *testing.T) {
	// stands in for ffmpeg: the arguments are written into the file asked for
	ffmpeg := filepath.Join(t.TempDir(), "ffmpeg")
	script := "#!/bin/sh\nfor last; do :; done\nprintf '%s\\n' \"$@\" > \"$last\"\n"
	if err := os.WriteFile(ffmpeg, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}

	// a 200 s track: verse 0-40 (rank 2), chorus 60-90 (rank 1), bridge 120-150 (rank 3)
	cut := func(status models.Status, ratio float64, readers ...string) *models.ProviderResult {
		return &models.ProviderResult{Provider: providers.Condense, Status: status, Out: &models.Outputs{Cut: &models.CutList{
			Duration: 200, Seconds: 100, Ratio: ratio, Providers: readers,
			Segments: []models.CutSegment{{Start: 0, End: 40, Rank: 2}, {Start: 60, End: 90, Rank: 1}, {Start: 120, End: 150, Rank: 3}},
		}}}
	}

	capped := cut(models.StatusComplete, 0.5, "gemini")
	capped.Out.Cut.MaxSeconds = 45

	spec := audio.Spec{Codec: "mp3", Channels: 1, Bitrate: 128}
	clip := func(start, end float64) []models.AnalyzedSegment {
		return []models.AnalyzedSegment{{Start: start, End: end, Label: "clip"}}
	}
	parts := func(ranges ...float64) []models.AnalyzedSegment {
		var out []models.AnalyzedSegment
		for i := 0; i < len(ranges); i += 2 {
			out = append(out, models.AnalyzedSegment{Start: ranges[i], End: ranges[i+1], Label: "condensed"})
		}
		return out
	}

	cases := []struct {
		name     string
		condense *models.ProviderResult
		max      time.Duration
		want     []models.AnalyzedSegment
	}{
		{"every part fits", cut(models.StatusComplete, 0.5, "gemini"), 120 * time.Second, parts(0, 40, 60, 90, 120, 150)},
		{"the best parts within the limit", cut(models.StatusComplete, 0.5, "gemini"), 90 * time.Second, parts(0, 40, 60, 90, 120, 140)},
		{"the chorus and the start of the verse", cut(models.StatusComplete, 0.5, "gemini"), 60 * time.Second, parts(0, 30, 60, 90)},
		{"the configured limit is shorter", capped, 90 * time.Second, parts(0, 15, 60, 90)},
		{"no limit of the provider", cut(models.StatusComplete, 0.5, "gemini"), 0, parts(0, 40, 60, 90, 120, 150)},

		// as before: the chorus of the structure, the middle without one
		{"no condense provider", nil, 60 * time.Second, clip(60, 120)},
		{"a failed one", cut(models.StatusFailed, 0.5, "gemini"), 60 * time.Second, clip(60, 120)},
		{"nothing worth cutting", cut(models.StatusComplete, 0.93, "gemini"), 60 * time.Second, clip(60, 120)},
		{"not a reader", cut(models.StatusComplete, 0.5, "openai_audio"), 60 * time.Second, clip(60, 120)},
		{"not a reader, a short track", cut(models.StatusComplete, 0.5, "openai_audio"), 300 * time.Second, clip(0, 200)},
	}

	for _, c := range cases {
		probe := &audio.Probe{Duration: 200}
		req := &providers.Request{
			Probe:   probe,
			Results: providers.NewResults(),
			Prep:    &audio.Preparer{Tools: &audio.Tools{FFmpeg: ffmpeg}, Original: "/job/original.flac", Probe: probe, Dir: t.TempDir(), Context: context.Background()},
		}
		if c.condense != nil {
			req.Results.Put(c.condense)
		}

		// the structure is known: without a cut the clip starts at the chorus
		structure := &models.ProviderResult{Provider: "songformer", Status: models.StatusComplete}
		structure.Ensure().Structure = []models.Section{{Start: 0, End: 60, Label: section.Verse}, {Start: 60, End: 90, Label: section.Chorus}}
		req.Results.Put(structure)

		f, err := Clip(context.Background(), req, "gemini", c.max, audio.WindowChorus, spec)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}

		if got := f.Analyzed("clip"); !slices.Equal(got, c.want) {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}

		condensed := c.want[0].Label == "condensed"
		args, _ := os.ReadFile(f.Path)
		if condensed != strings.Contains(string(args), "-filter_complex") || !strings.Contains(string(args), "libmp3lame") {
			t.Errorf("%s: args %q", c.name, args)
		}
		if c.max > 0 && f.Duration > c.max.Seconds() {
			t.Errorf("%s: %v s over the limit", c.name, f.Duration)
		}
	}
}

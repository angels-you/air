package jobs

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/openai"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
)

// recognitionSource supplies deterministic analyzer results to the pipeline.
type recognitionSource struct {
	fake
	out *models.Outputs
}

// Info permits a fixture to run without a price.
func (a recognitionSource) Info() providers.Info {
	return providers.Info{Kind: models.KindLocal, Free: true}
}

// Analyze returns the fixture for this source.
func (a recognitionSource) Analyze(context.Context, *providers.Request) (*models.ProviderResult, error) {
	return &models.ProviderResult{Provider: a.name, Status: models.StatusComplete, Out: a.out}, nil
}

// TestLyricsRecognition exercises provider scheduling, budget and early publication.
func TestLyricsRecognition(t *testing.T) {
	src := files(t, map[string]string{"a.flac": sine(t, "3")})
	for _, answer := range []string{
		`{"recognition":[{"artist":" A ","title":"T"},{"artist":"a","title":"t"},{"artist":"","title":"X"},{"artist":"B","title":"Other"}]}`,
		`{"recognition":[]}`,
		`{"recognition":[{"artist":"A","title":"T","isrc":"invented"}]}`,
		"refuse:no",
	} {
		oa := mockOpenAI(t, answer)
		p, _ := setup(t, oa.srv.URL)
		var cfg openai.Config
		cfg.Defaults()
		cfg.APIKey, cfg.BaseURL, cfg.SummaryModel, cfg.Insecure = "test-key", oa.srv.URL+"/v1", "test-model", true
		prompt, err := openai.LoadPrompt(filepath.Join(root, "prompts/lyrics_recognition.md"))
		if err != nil {
			t.Fatal(err)
		}
		s, err := schema.Load(filepath.Join(root, "schemas/lyrics_recognition.json"))
		if err != nil {
			t.Fatal(err)
		}
		p.Registry.Register(openai.NewLyrics(cfg, prompt, s, nil))
		p.Registry.Register(recognitionSource{
			fake: fake{name: "audd", caps: []models.Capability{models.CapabilityRecognition}},
			out: &models.Outputs{Recognition: models.Recognitions{
				{Matched: true, Artist: "A", Title: "T", Method: models.MethodAudioFingerprint, ISRC: "audio-only"},
			}},
		})
		lyrics := &models.Lyrics{Text: "тестовая строка"}
		p.Registry.Register(recognitionSource{
			fake: fake{name: "new_transcriber", caps: []models.Capability{models.CapabilityLyrics}},
			out:  &models.Outputs{Lyrics: lyrics},
		})
		body := `{"job_id":"matches","artist":"private-artist","url":"` + src.URL + `/a.flac","options":{"summary":false,"providers":["audd","new_transcriber","openai_lyrics"]}}`
		res, sent := runParts(t, p, body)
		validResult(t, res)
		if oa.responses.Load() != 1 || res.Cost.Providers["openai_lyrics"] != 0.006 || res.Usage.InputTokens != 1000 {
			t.Fatalf("requests %d, cost %+v, providers %+v", oa.responses.Load(), res.Cost, res.Providers)
		}
		input := oa.lastInput.Load().(string)
		if !strings.Contains(input, lyrics.Text) || !strings.Contains(input, `"strict":true`) || !strings.Contains(input, `"store":false`) ||
			strings.Contains(input, "audio-only") || strings.Contains(input, "private-artist") || strings.Contains(input, src.URL) {
			t.Fatalf("unexpected input: %s", input)
		}
		want := 3
		status := models.StatusComplete
		switch {
		case strings.Contains(answer, "invented"), strings.HasPrefix(answer, "refuse"):
			want, status = 1, models.StatusPartial
		case strings.Contains(answer, "[]"):
			want = 1
		}
		if res.Status != status || len(res.Recognition) != want || res.Recognition[0].Provider != "audd" {
			t.Fatalf("status %s, matches %+v", res.Status, res.Recognition)
		}
		if want == 3 && (res.Recognition[1].Artist != "A" || res.Recognition[2].Title != "Other" ||
			res.Recognition[1].Provider != "openai_lyrics" || res.Provenance["recognition.2"].Method != models.MethodLyricsInference) {
			t.Fatal("lyrics candidates or provenance lost")
		}
		count := 0
		for _, m := range sent {
			if m.Part == models.PartFingerprint {
				count++
				validPart(t, m)
				if cut(t, m) != cut(t, res.Message(m.Key)) {
					t.Fatal("fingerprint published before the lyrics result")
				}
			}
		}
		if count != 1 {
			t.Fatalf("fingerprint published %d times", count)
		}

		lyrics.Language, lyrics.Text = "ru", "  "
		res = run(t, p, body)
		if oa.responses.Load() != 1 || res.Providers["openai_lyrics"].Status != models.StatusSkipped || len(res.Recognition) != 1 {
			t.Fatal("language without words must skip lyrics recognition")
		}
	}
}

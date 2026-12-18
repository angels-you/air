package jobs

import (
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/angels-you/air/internal/providers/local"
	"github.com/angels-you/air/internal/providers/openai"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
	structuremath "github.com/angels-you/air/services/structure-math"
)

const structureAnswer = `{"provider":"structure-gpt","duration":6,"segments":[{"start":0,"end":3,"label":"intro"},{"start":3,"end":6,"label":"chorus"}]}`

type structureFixture struct {
	*Pipeline
	api   *openAI
	model *primary
}

// setup registers both real fallback adapters with the mock Responses API.
func (a *structureFixture) setup(t *testing.T, answer string) {
	t.Helper()
	a.api = mockOpenAI(t, answer)
	a.Pipeline, _ = setup(t, a.api.srv.URL)
	a.Runner.StrictBudget = false
	a.Runner.ProviderConcurrency = 1
	math := local.NewStructureMath(structuremath.Defaults())
	a.model = &primary{StructureMath: math}
	a.Registry.Register(a.model)
	a.Registry.Register(math)
	prompt, err := openai.LoadPrompt(filepath.Join(root, "prompts/structure_gpt.md"))
	if err != nil {
		t.Fatal(err)
	}
	s, err := schema.Load(filepath.Join(root, "schemas/structure_gpt.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg openai.Config
	cfg.Defaults()
	cfg.APIKey, cfg.BaseURL, cfg.Insecure = "test-key", a.api.srv.URL+"/v1", true
	a.Registry.Register(openai.NewStructure(cfg, openai.StructureConfig{Enabled: true, Model: "vision", Timeout: time.Second}, prompt, s, nil))
}

// TestStructureChain verifies sequential calls, generated waveforms and one final structure.
func TestStructureChain(t *testing.T) {
	src := files(t, map[string]string{"tone": sine(t, "6")})
	for _, mode := range []string{"success", "empty", "error", "invalid", "budget", "excluded", "hidden"} {
		var f structureFixture
		answer := structureAnswer
		if mode == "invalid" {
			answer = strings.Replace(answer, `"start":3`, `"start":4`, 1)
		}
		f.setup(t, answer)
		f.model.mode = "empty"
		extra := ""
		want, calls := models.StructureGPT, int32(1)
		switch mode {
		case "success":
			f.model.mode, want, calls = mode, models.SongFormer, 0
		case "error":
			f.model.mode = mode
			extra = `,"technical":false`
		case "invalid":
			want = models.StructureMath
			extra = `,"technical":false`
		case "budget":
			f.Runner.StrictBudget = true
			want, calls = models.StructureMath, 0
		case "excluded":
			extra = `,"exclude":["structure-gpt"]`
			want, calls = models.StructureMath, 0
		case "hidden":
			extra = `,"structure":false`
			calls = 0
		}
		r, sent := runParts(t, f.Pipeline, `{"job_id":"`+mode+`","url":"`+src.URL+`/tone","options":{"profile":"custom","providers":["songformer"],"summary":false`+extra+`}}`)
		validResult(t, r)
		if f.api.responses.Load() != calls {
			t.Fatalf("%s: unexpected calls %d, %+v", mode, f.api.responses.Load(), r.Providers)
		}
		if mode == "hidden" {
			if len(r.Structure) != 0 {
				t.Fatal(r.Structure)
			}
			continue
		}
		checkStructurePart(t, r, sent)
		if f.model.calls != 1 || len(r.Structure) == 0 || r.Structure[0].Provider != want || (r.Providers[models.StructureMath].Status == models.StatusComplete) != (want == models.StructureMath) {
			t.Fatalf("%s: %+v %+v %+v", mode, r.Structure, r.Providers, r.Errors)
		}
		if calls == 1 {
			body := f.api.lastInput.Load().(string)
			if strings.Contains(body, src.URL) || !strings.Contains(body, `"model":"vision"`) || !strings.Contains(body, "data:image/png;base64,iVBOR") || !strings.Contains(body, "seconds = 6") || !strings.Contains(body, `"chorus"`) || r.Usage.Requests != 1 {
				t.Fatalf("%s: unexpected waveform payload or usage", mode)
			}
		}
	}
}

// TestStructureGPTWaveform checks standalone jobs and recovery from unusable responses.
func TestStructureGPTWaveform(t *testing.T) {
	for _, answer := range []string{structureAnswer, "refuse:no", `{}`, strings.Replace(structureAnswer, "intro", "bad-label", 1), `{"provider":"structure-gpt","duration":6,"segments":[]}`} {
		var f structureFixture
		f.setup(t, answer)
		f.Tools, f.Downloader = nil, nil
		r, sent := runParts(t, f.Pipeline, `{"job_id":"wave","waveform":"ABCD","technical":{"duration":6,"sha256":"abcd"},"options":{"profile":"custom","providers":["structure-gpt"]}}`)
		validResult(t, r)
		checkStructurePart(t, r, sent)
		want := models.StructureMath
		if answer == structureAnswer {
			want = models.StructureGPT
			if r.Status != models.StatusComplete {
				t.Fatal(r.Status, r.Errors)
			}
		}
		if f.api.responses.Load() != 1 || len(r.Structure) == 0 || r.Structure[0].Provider != want || r.Structure[len(r.Structure)-1].End != 6 {
			t.Fatalf("%s: %+v %+v", answer, r.Structure, r.Errors)
		}
	}
}

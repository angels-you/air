package providers

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
)

func profiles(t *testing.T) *Profiles {
	t.Helper()
	p, err := LoadProfiles(filepath.Join("..", "..", "config", "profiles.json"))
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// registry has the providers of the shipped profiles, every one enabled
// except gemini (off in the configuration).
func registry(t *testing.T) *Registry {
	r := &Registry{
		Profiles: profiles(t),
	}

	local := Info{Kind: models.KindLocal, Verified: true, Free: true}
	api := Info{Kind: models.KindAPI, Verified: true, SendsAudio: true}

	add := func(name string, info Info, caps ...models.Capability) {
		r.Register(&fake{name: name, info: info, caps: caps})
	}

	add("ffmpeg", Info{Kind: models.KindLocal, Verified: true, Free: true, Required: true}, models.CapabilityTechnical)
	add("chromaprint", local, models.CapabilityFingerprint)
	add("librosa", local, models.CapabilityTempo)
	add("clap", local, models.CapabilityGenre, models.CapabilityAudioEmbedding)
	add("whisper", local, models.CapabilityLyrics)
	add("demucs", local, models.CapabilitySeparation)
	add("openai_audio", api, models.CapabilityGenre)
	add("reccobeats", api, models.CapabilityTempo)
	add("musicbrainz", Info{Kind: models.KindAPI, Verified: true, SendsData: true, Free: true}, models.CapabilityMetadata)
	add("openai_summary", Info{Kind: models.KindAPI, Stage: StageAggregate, Verified: true, SendsData: true, Required: true}, models.CapabilityDescription)
	add("openai_embeddings", Info{Kind: models.KindAPI, Stage: StageEmbed, Verified: true, SendsData: true}, models.CapabilityTextEmbedding)

	r.Register(&fake{name: "gemini", off: true, info: api, caps: []models.Capability{models.CapabilityGenre}})
	return r
}

func job(o func(*models.Options)) *models.Job {
	j := &models.Job{JobID: "j1", URL: "https://x/y", Options: models.DefaultOptions()}
	if o != nil {
		o(&j.Options)
	}
	return j
}

func refused(p *Plan, name string) *models.ProviderResult {
	for _, r := range p.Refused {
		if r.Provider == name {
			return r
		}
	}
	return nil
}

// TestLoadShippedProfiles checks explicit profile selection on the wire too.
func TestLoadShippedProfiles(t *testing.T) {
	p := profiles(t)
	wire, err := schema.Load(filepath.Join("..", "..", "schemas", "job.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"runpod", "runpod_bundle", "technical", "local", "basic", "standard", "advanced", "full", "custom"} {
		j := job(nil)
		j.Options.Profile = name
		raw, err := json.Marshal(j)
		if err != nil {
			t.Fatal(err)
		}
		if err = wire.ValidateJSON(raw); err != nil {
			t.Errorf("profile %s rejected by job schema: %v", name, err)
		}
		if _, ok := p.Get(name); !ok {
			t.Errorf("profile %s missing", name)
		}
	}

	std := p.Expand("standard")
	for _, n := range []string{"ffmpeg", "librosa", "chromaprint", "openai_summary", "openai_embeddings", "clap", "openai_audio", "whisper", "reccobeats", "musicbrainz"} {
		if !slices.Contains(std, n) {
			t.Errorf("standard lacks %s: %v", n, std)
		}
	}
	adv := p.Expand("advanced")
	if !slices.Contains(adv, "clap") || !slices.Contains(adv, "demucs") || !slices.Contains(adv, "librosa") {
		t.Errorf("advanced = %v", adv)
	}
	if prof, _ := p.Get("technical"); prof.WantsSummary() {
		t.Error("technical wants no summary")
	}
}

// TestBundlePlan checks isolation when the server has not opted into combined analysis.
func TestBundlePlan(t *testing.T) {
	r := registry(t)
	r.Register(&fake{name: models.RunpodBundle, caps: []models.Capability{models.CapabilityTempo}})
	j := job(nil)
	j.Options.Profile = "full"
	plan, err := r.Plan(j, "")
	if err != nil || plan.Has(models.RunpodBundle) {
		t.Fatal("implicit remote provider", err)
	}
	j.Options.Providers = []string{models.RunpodBundle, "clap"}
	if _, err = r.Plan(j, ""); !errors.Is(err, ErrProfile) {
		t.Fatal("allowed duplicate models")
	}
	j.Options.Profile = models.RunpodBundle
	if _, err = r.Plan(j, ""); !errors.Is(err, ErrProfile) {
		t.Fatal("allowed bundle override")
	}
	j.Options.Providers = nil
	plan, err = r.Plan(j, "")
	if err != nil || plan.Summary || !slices.Equal(plan.Names(), []string{"ffmpeg", models.RunpodBundle}) {
		t.Fatal("unexpected bundle plan", err)
	}
}

// TestFullBundle checks defaults, explicit full, recognition, exclusions and overrides.
func TestFullBundle(t *testing.T) {
	r := registry(t)
	r.BundleFull = true
	r.Register(&fake{name: "audd", caps: []models.Capability{models.CapabilityRecognition}})
	r.Register(&fake{name: "allinone", caps: []models.Capability{models.CapabilityStructure}})
	r.Register(&fake{name: models.RunpodBundle, caps: []models.Capability{models.CapabilityTempo}})
	j := job(nil)
	for _, profile := range []string{"", "full"} {
		j.Options.Profile = profile
		p, err := r.Plan(j, "full")
		if err != nil || !p.Summary || !p.Has(models.RunpodBundle) || !p.Has("audd") || !p.Has("chromaprint") || !p.Has(OpenAISummary) || !p.Has("openai_audio") {
			t.Fatal("incomplete full plan", err)
		}
		for _, name := range []string{"clap", "demucs", "allinone", "whisper"} {
			if p.Has(name) {
				t.Fatal("duplicate model", name)
			}
		}
	}
	for _, name := range []string{"clap", "demucs", "allinone", "whisper", models.RunpodBundle} {
		j.Options.Exclude = []string{name}
		p, err := r.Plan(j, "full")
		if err != nil || p.Has(models.RunpodBundle) || p.Has(name) || !p.Has("audd") {
			t.Fatal("ignored exclusion", name, err)
		}
	}
	j.Options.Exclude = []string{"audd"}
	p, err := r.Plan(j, "full")
	if err != nil || !p.Has(models.RunpodBundle) || p.Has("audd") {
		t.Fatal("unrelated exclusion", err)
	}
	j.Options.Providers = []string{"clap"}
	p, err = r.Plan(j, "full")
	if err != nil || !p.Has("clap") || p.Has(models.RunpodBundle) {
		t.Fatal("provider list overridden", err)
	}
}

func TestProfilesValidate(t *testing.T) {
	loop := &Profiles{Profiles: map[string]Profile{"a": {Extends: "b"}, "b": {Extends: "a"}}}
	if loop.Validate() == nil {
		t.Error("extends loop accepted")
	}
	unknown := &Profiles{Profiles: map[string]Profile{"a": {Extends: "zzz"}}}
	if unknown.Validate() == nil {
		t.Error("unknown parent accepted")
	}
	if (&Profiles{}).Validate() == nil {
		t.Error("empty profiles accepted")
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "p.json")
	os.WriteFile(path, []byte(`{"profiles":{"x":{"extends":"x"}}}`), 0o600)
	if _, err := LoadProfiles(path); err == nil {
		t.Error("LoadProfiles self extends")
	}
	if _, err := LoadProfiles(filepath.Join(dir, "missing")); err == nil {
		t.Error("LoadProfiles missing file")
	}
}

func TestPlanBasic(t *testing.T) {
	r := registry(t)
	plan, err := r.Plan(job(func(o *models.Options) { o.Profile = "basic" }), "standard")
	if err != nil {
		t.Fatal(err)
	}

	want := []string{"ffmpeg", "chromaprint", "librosa", "openai_summary", "openai_embeddings"}
	if !slices.Equal(plan.Names(), want) {
		t.Errorf("basic = %v, want %v (registration order)", plan.Names(), want)
	}
	if !plan.Summary || plan.Profile != "basic" {
		t.Errorf("plan = %+v", plan)
	}
}

func TestPlanDefaultProfile(t *testing.T) {
	r := registry(t)
	plan, err := r.Plan(job(nil), "standard")
	if err != nil {
		t.Fatal(err)
	}
	if plan.Profile != "standard" {
		t.Errorf("profile %s", plan.Profile)
	}
	for _, n := range []string{"ffmpeg", "clap", "whisper", "openai_audio", "reccobeats", "musicbrainz", "librosa", "openai_summary"} {
		if !plan.Has(n) {
			t.Errorf("standard lacks %s: %v", n, plan.Names())
		}
	}
	if plan.Has("demucs") || plan.Has("gemini") {
		t.Errorf("standard has advanced providers: %v", plan.Names())
	}
	if plan.Run[0].Provider.Name() != "ffmpeg" {
		t.Errorf("ffmpeg first: %v", plan.Names())
	}
}

func TestPlanTechnical(t *testing.T) {
	r := registry(t)
	plan, err := r.Plan(job(func(o *models.Options) { o.Profile = "technical" }), "standard")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(plan.Names(), []string{"ffmpeg", "chromaprint", "librosa"}) || plan.Summary {
		t.Errorf("technical = %v summary %v", plan.Names(), plan.Summary)
	}

	// even when the job names the summary
	plan, _ = r.Plan(job(func(o *models.Options) { o.Profile = "technical"; o.Providers = []string{"openai_summary", "librosa"} }), "standard")
	if plan.Has("openai_summary") {
		t.Error("technical profile ran the summary")
	}
}

func TestPlanSummaryFalse(t *testing.T) {
	r := registry(t)
	plan, err := r.Plan(job(func(o *models.Options) { o.Profile = "basic"; o.Summary = false }), "standard")
	if err != nil {
		t.Fatal(err)
	}
	if plan.Has("openai_summary") || plan.Has("openai_embeddings") || plan.Summary {
		t.Errorf("summary=false: %v", plan.Names())
	}
	if !plan.Has("ffmpeg") || !plan.Has("librosa") {
		t.Errorf("technical providers lost: %v", plan.Names())
	}
	found := false
	for _, w := range plan.Warnings {
		found = found || strings.Contains(w, "openai_embeddings")
	}
	if !found {
		t.Errorf("warnings = %v", plan.Warnings)
	}
}

func TestPlanExclude(t *testing.T) {
	r := registry(t)
	plan, err := r.Plan(job(func(o *models.Options) { o.Profile = "basic"; o.Exclude = []string{"librosa", "ffmpeg", "nothing"} }), "standard")
	if err != nil {
		t.Fatal(err)
	}
	if plan.Has("librosa") {
		t.Error("excluded librosa planned")
	}
	if !plan.Has("ffmpeg") || plan.Run[0].Provider.Name() != "ffmpeg" {
		t.Errorf("ffmpeg is not excludable: %v", plan.Names())
	}
	if len(plan.Warnings) == 0 || !strings.Contains(plan.Warnings[0], "ffmpeg") {
		t.Errorf("warnings = %v", plan.Warnings)
	}
}

func TestPlanJobProvidersCannotEnable(t *testing.T) {
	r := registry(t)
	plan, err := r.Plan(job(func(o *models.Options) { o.Providers = []string{" Gemini ", "clap", "clap", "mystery"} }), "standard")
	if err != nil {
		t.Fatal(err)
	}

	if plan.Has("gemini") {
		t.Fatal("options.providers enabled a provider that is off")
	}
	g := refused(plan, "gemini")
	if g == nil || g.Status != models.StatusDisabled || g.Error.Code != models.CodeProviderDisabled {
		t.Errorf("gemini refusal = %+v", g)
	}

	m := refused(plan, "mystery")
	if m == nil || m.Status != models.StatusUnavailable || m.Error.Code != models.CodeNotImplemented {
		t.Errorf("unknown provider = %+v", m)
	}

	if !slices.Equal(plan.Names(), []string{"ffmpeg", "clap", "openai_summary"}) {
		t.Errorf("job list plan = %v", plan.Names())
	}
}

func TestPlanCustom(t *testing.T) {
	r := registry(t)
	if _, err := r.Plan(job(func(o *models.Options) { o.Profile = "custom" }), "standard"); !errors.Is(err, ErrProfile) {
		t.Errorf("custom without providers: %v", err)
	}

	plan, err := r.Plan(job(func(o *models.Options) { o.Profile = "custom"; o.Providers = []string{"whisper", "demucs"} }), "standard")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(plan.Names(), []string{"ffmpeg", "whisper", "demucs", "openai_summary"}) {
		t.Errorf("custom = %v", plan.Names())
	}

	if _, err := r.Plan(job(func(o *models.Options) { o.Profile = "nope" }), "standard"); !errors.Is(err, ErrProfile) {
		t.Errorf("unknown profile: %v", err)
	}
}

func TestPlanFull(t *testing.T) {
	r := registry(t)
	plan, err := r.Plan(job(func(o *models.Options) { o.Profile = "full" }), "standard")
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Run)+len(plan.Refused) != len(r.Names()) {
		t.Errorf("full: run %v refused %d of %d", plan.Names(), len(plan.Refused), len(r.Names()))
	}
	if plan.Has("gemini") {
		t.Error("full ran a provider that is off")
	}
}

func TestPlanAdmit(t *testing.T) {
	r := registry(t)
	r.Register(&fake{name: "off", off: true, info: Info{Verified: true}})
	r.Register(&fake{name: "nokey", checkErr: errors.New("OFF_API_KEY is empty"), info: Info{Verified: true}})
	r.Register(&fake{name: "badkey", checkErr: models.NewError(models.CodeInvalidCredentials, "bad", false, nil), info: Info{Verified: true}})
	r.Register(&fake{name: "lyricsonly", caps: []models.Capability{models.CapabilityLyrics}, info: Info{Kind: models.KindLocal, Verified: true}})
	r.Register(NewCyanite(PendingConfig{Enabled: true}))

	plan, err := r.Plan(job(func(o *models.Options) {
		o.Profile = "custom"
		o.Lyrics = false
		o.Providers = []string{"off", "nokey", "badkey", "lyricsonly", "cyanite"}
	}), "standard")
	if err != nil {
		t.Fatal(err)
	}

	cases := map[string][2]string{
		"off":        {string(models.StatusDisabled), models.CodeProviderDisabled},
		"nokey":      {string(models.StatusUnavailable), models.CodeMissingCredentials},
		"badkey":     {string(models.StatusUnavailable), models.CodeInvalidCredentials},
		"lyricsonly": {string(models.StatusSkipped), models.CodeNotRequested},
		"cyanite":    {string(models.StatusUnavailable), models.CodeNotImplemented},
	}
	for name, want := range cases {
		x := refused(plan, name)
		if x == nil {
			t.Errorf("%s not refused", name)
			continue
		}
		if string(x.Status) != want[0] || x.Error.Code != want[1] {
			t.Errorf("%s: %s %s, want %v", name, x.Status, x.Error.Code, want)
		}
	}

	if errs := r.Check(); errs["nokey"] == nil || errs["off"] != nil || errs["ffmpeg"] != nil {
		t.Errorf("Check = %v", errs)
	}
}

func TestPlanRaw(t *testing.T) {
	r := registry(t)
	get := func(raw, global bool) map[string]bool {
		r.RawResults = global
		plan, _ := r.Plan(job(func(o *models.Options) { o.Profile = "basic"; o.Raw = raw }), "standard")
		out := map[string]bool{}
		for _, p := range plan.Run {
			out[p.Provider.Name()] = p.Raw
		}
		return out
	}

	if m := get(true, true); !m["librosa"] || !m["ffmpeg"] {
		t.Errorf("raw allowed: %v", m)
	}
	if m := get(true, false); m["librosa"] {
		t.Error("RAW_RESULTS=false must win")
	}
	if m := get(false, true); m["librosa"] {
		t.Error("raw not asked")
	}
}

func TestHealth(t *testing.T) {
	r := &Registry{}
	r.Register(&fake{name: "a", info: Info{Verified: true}})
	r.Register(&fake{name: "b", off: true})
	r.Register(&fake{name: "c", checkErr: errors.New("no key")})

	states := r.Health(context.Background())
	if len(states) != 3 || !states[0].Available || states[1].Enabled || states[1].Available || states[2].Available || states[2].Reason != "no key" {
		t.Errorf("health = %+v", states)
	}
	if !slices.Equal(r.Enabled(), []string{"a", "c"}) {
		t.Errorf("enabled = %v", r.Enabled())
	}
}

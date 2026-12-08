package jobs

import (
	"context"
	"encoding/json"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	airnats "github.com/angels-you/air/internal/nats"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
)

// runParts processes a job json and collects the parts it sent on the way.
func runParts(t *testing.T, p *Pipeline, body string) (*models.Result, []*models.Message) {
	t.Helper()

	var j models.Job
	if err := json.Unmarshal([]byte(body), &j); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	var mu sync.Mutex
	var sent []*models.Message

	res := p.Process(ctx, &airnats.Delivery{Job: &j, Raw: []byte(body), Attempt: 1, Part: func(m *models.Message) {
		mu.Lock()
		sent = append(sent, m)
		mu.Unlock()
	}})

	return res, sent
}

// validPart checks a part against schemas/part.json.
func validPart(t *testing.T, m *models.Message) {
	t.Helper()

	s, err := schema.Load(filepath.Join(root, "schemas/part.json"))
	if err != nil {
		t.Fatal(err)
	}

	data, _ := json.Marshal(m.Body)
	if err := s.ValidateJSON(data); err != nil {
		t.Fatalf("part %s does not match schemas/part.json: %v\n%.600s", m.Key, err, data)
	}

	// and the head alone with a reference, as a large part is published
	data, _ = json.Marshal(m.Stub(&models.ObjectRef{Bucket: "b", Name: "n", Size: 1, SHA256: "s"}))
	if err := s.ValidateJSON(data); err != nil {
		t.Fatalf("stub of %s does not match schemas/part.json: %v\n%s", m.Key, err, data)
	}
}

// cut is a part without its times: what must equal the cut of the report.
func cut(t *testing.T, m *models.Message) string {
	t.Helper()

	data, err := json.Marshal(m.Body)
	if err != nil {
		t.Fatal(err)
	}

	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal(err)
	}
	delete(v, "elapsed_ms")
	delete(v, "updated")

	// the summary ends after these parts: its state is not theirs
	out, _ := json.Marshal(v)
	return string(out)
}

func TestPartsGoOutAsProvidersEnd(t *testing.T) {
	tone := sine(t, "6")
	src := files(t, map[string]string{"a.flac": tone})
	oa := mockOpenAI(t, validSummary())
	p, temp := setup(t, oa.srv.URL)

	res, sent := runParts(t, p, `{"job_id":"parts1","id":"track-1","uid":3,"url":"`+src.URL+`/a.flac","options":{"profile":"standard","exclude":["chromaprint"]}}`)
	validResult(t, res)
	noJobFolders(t, temp)

	if res.Status != models.StatusComplete && res.Status != models.StatusPartial {
		t.Fatalf("status = %s %+v", res.Status, res.Errors)
	}

	// every message of the job was sent while it ran, each once
	var order []string
	for _, m := range sent {
		order = append(order, m.Key)
	}
	sorted := slices.Clone(order)
	slices.Sort(sorted)
	want := slices.Clone(models.PartKeys)
	slices.Sort(want)
	if !slices.Equal(sorted, want) {
		t.Fatalf("sent = %v", order)
	}

	// the file and the tone before the summary
	at := func(key string) int { return slices.Index(order, key) }
	if at("base") > at("genres") || at("base") > at("sum") || at("tone") > at("sum") || at("struct") > at("sum") || at("vectors") > at("sum") {
		t.Fatalf("order = %v", order)
	}

	// each is the cut of the final report and has the ids of the job
	for _, m := range sent {
		validPart(t, m)
		h := m.Head()
		if h.ID != "track-1" || h.UID != 3 || h.JobID != "parts1" || h.Part != models.PartOf(m.Key) || h.SchemaVersion != models.SchemaVersion {
			t.Fatalf("%s head = %+v", m.Key, h)
		}
		if h.ElapsedMS > res.ElapsedMS || h.Status != res.Parts[m.Key].Status {
			t.Fatalf("%s: %+v, the report has %+v after %d ms", m.Key, h, res.Parts[m.Key], res.ElapsedMS)
		}
		if got, final := cut(t, m), cut(t, res.Message(m.Key)); got != final {
			t.Fatalf("%s sent early differs from the report:\n%s\n%s", m.Key, got, final)
		}
	}

	validPart(t, res.Complete())

	// the states: librosa is not running (not a failure), nothing finds a
	// structure or lyrics
	states := map[string]models.Status{}
	for key, st := range res.Parts {
		states[key] = st.Status
	}
	for key, status := range map[string]models.Status{
		"base": models.StatusComplete, "tone": models.StatusSkipped, "struct": models.StatusSkipped, "lyrics": models.StatusSkipped,
		"fingerprint": models.StatusSkipped, "genres": models.StatusComplete, "mood": models.StatusComplete, "sum": models.StatusComplete,
		"similar": models.StatusComplete, "vectors": models.StatusSkipped,
	} {
		if states[key] != status {
			t.Fatalf("%s is %s, want %s: %v", key, states[key], status, states)
		}
	}

	// the data is where it belongs
	by := map[string]*models.Message{}
	for _, m := range sent {
		by[m.Key] = m
	}
	if b := by["base"].Body.(*models.ResultBase); b.Technical == nil || b.Technical.Format != "flac" || b.Providers["ffmpeg"] == nil || b.Provenance["technical"].Provider != "ffmpeg" {
		t.Fatalf("base = %+v", b)
	}
	if g := by["genres"].Body.(*models.ResultGenres); g.Genres == nil || g.Genres.Primary != "experimental" {
		t.Fatalf("genres = %+v", g)
	}
	if m := by["mood"].Body.(*models.ResultMood); m.Mood == nil || m.Mood.Moods[0] != "calm" {
		t.Fatalf("mood = %+v", m)
	}
	if s := by["sum"].Body.(*models.ResultSum); s.Summary == nil || s.Summary.SearchText != "sine tone" || s.Report == nil || s.Report.Model != "test-model" {
		t.Fatalf("sum = %+v", s)
	}
	if s := by["similar"].Body.(*models.ResultSimilar); len(s.Artists) != 1 || s.Artists[0].Name != "Nobody" {
		t.Fatalf("similar = %+v", s)
	}
	// text embeddings were made (the test turns them on) and are in the
	// report of the check page, never in the vectors part
	if v := by["vectors"].Body.(*models.ResultVectors); len(v.Embeddings) != 0 || len(res.Embeddings) != 3 {
		t.Fatalf("vectors = %+v, report embeddings = %d", v, len(res.Embeddings))
	}
	if tn := by["tone"].Body.(*models.ResultTone); tn.Providers["librosa"] == nil || tn.Providers["librosa"].Error == nil {
		t.Fatalf("tone = %+v", tn)
	}
}

func TestPartsOfATechnicalJobAndAFailure(t *testing.T) {
	tone := sine(t, "6")
	src := files(t, map[string]string{"a.flac": tone, "bad.flac": ""})
	p, _ := setup(t, "http://127.0.0.1:1")

	// no summary asked: its parts are skipped, not failed
	res, sent := runParts(t, p, `{"job_id":"parts2","url":"`+src.URL+`/a.flac","options":{"profile":"technical","exclude":["chromaprint"]}}`)
	if len(sent) != len(models.PartKeys) || res.Parts["sum"].Status != models.StatusSkipped || res.Parts["genres"].Status != models.StatusSkipped || res.Parts["base"].Status != models.StatusComplete {
		t.Fatalf("sent %d, parts = %+v", len(sent), res.Parts)
	}
	for _, m := range sent {
		if m.Head().ID != nil {
			t.Fatalf("%s has the id %v of a job without one", m.Key, m.Head().ID)
		}
	}

	// a job that fails before the providers sends nothing itself: the
	// report says failed for every part
	res, sent = runParts(t, p, `{"job_id":"parts3","id":9,"url":"`+src.URL+`/missing.flac"}`)
	if len(sent) != 0 || res.Status != models.StatusFailed {
		t.Fatalf("sent %d, status %s", len(sent), res.Status)
	}
	for _, m := range append(res.Messages(), res.Complete()) {
		validPart(t, m)
		h := m.Head()
		if h.Status != models.StatusFailed || len(h.Errors) == 0 || h.ID != int64(9) {
			t.Fatalf("%s = %+v", m.Key, h)
		}
	}
}

// fake is a planned provider with capabilities.
type fake struct {
	name string
	caps []models.Capability
}

func (a fake) Name() string                      { return a.name }
func (a fake) Version() string                   { return "1" }
func (a fake) Enabled() bool                     { return true }
func (a fake) Capabilities() []models.Capability { return a.caps }
func (a fake) Analyze(context.Context, *providers.Request) (*models.ProviderResult, error) {
	return nil, nil
}

func TestPartStates(t *testing.T) {
	plan := &providers.Plan{Summary: true}
	for _, p := range []fake{
		{providers.FFmpeg, []models.Capability{models.CapabilityTechnical, models.CapabilityMetadata}},
		{"librosa", []models.Capability{models.CapabilityTempo, models.CapabilityHarmony}},
		{"allinone", []models.Capability{models.CapabilityStructure, models.CapabilityTempo}},
		{"songformer", []models.Capability{models.CapabilityStructure}},
		{"whisper", []models.Capability{models.CapabilityLyrics}},
		{"clap", []models.Capability{models.CapabilityGenre, models.CapabilityAudioEmbedding}},
		{providers.OpenAISummary, []models.Capability{models.CapabilityGenre, models.CapabilitySimilarArtists}},
		{"demucs", []models.Capability{models.CapabilitySeparation}},
		{"openai_embeddings", []models.Capability{models.CapabilityTextEmbedding}},
	} {
		plan.Run = append(plan.Run, &providers.Planned{Provider: p})
	}

	o := models.DefaultOptions()
	results := providers.NewResults()
	put := func(name string, status models.Status) {
		results.Put(&models.ProviderResult{Provider: name, Status: status})
	}

	// nothing ended: only the part without providers is final (ffmpeg is
	// not a provider of the fingerprint part)
	states, final := partStates(o, plan, results)
	for key, done := range final {
		if done != (key == "fingerprint") {
			t.Fatalf("%s final = %v before any result", key, done)
		}
	}
	// the tone is made of the fast analyzer alone, never of the structure model
	if states["fingerprint"].Status != models.StatusSkipped || len(states["tone"].Providers) != 1 || states["tone"].Providers[0] != "librosa" {
		t.Fatalf("states = %+v %+v", states["fingerprint"], states["tone"])
	}

	// the file and the tone are known at once, while the structure model
	// still runs
	put(providers.FFmpeg, models.StatusComplete)
	put("librosa", models.StatusComplete)
	put("songformer", models.StatusComplete)
	states, final = partStates(o, plan, results)
	if !final["base"] || states["base"].Status != models.StatusComplete || !final["tone"] || states["tone"].Status != models.StatusComplete || final["struct"] || final["sum"] {
		t.Fatalf("final = %v", final)
	}

	// a timeout among answers is partial, alone it is failed, a provider
	// that did not run is skipped
	// the lyrics part waits for the separation too: the stems are in it
	put("allinone", models.StatusTimeout)
	put("whisper", models.StatusFailed)
	put("clap", models.StatusUnavailable)
	if _, final = partStates(o, plan, results); final["lyrics"] {
		t.Fatal("lyrics are final before the separation ended")
	}
	put("demucs", models.StatusFailed)
	states, final = partStates(o, plan, results)
	for key, want := range map[string]models.Status{
		"tone": models.StatusComplete, "struct": models.StatusPartial, "lyrics": models.StatusFailed, "vectors": models.StatusSkipped,
	} {
		if !final[key] || states[key].Status != want {
			t.Fatalf("%s = %s (final %v), want %s", key, states[key].Status, final[key], want)
		}
	}
	if final["genres"] || final["similar"] {
		t.Fatalf("final before the summary = %v", final)
	}

	// a summary that was asked for and did not run fails its parts; the
	// similar part has nothing then
	put(providers.OpenAISummary, models.StatusSkipped)
	states, final = partStates(o, plan, results)
	for key, want := range map[string]models.Status{
		"genres": models.StatusFailed, "mood": models.StatusFailed, "sum": models.StatusFailed, "similar": models.StatusSkipped,
	} {
		if !final[key] || states[key].Status != want {
			t.Fatalf("%s = %s (final %v), want %s", key, states[key].Status, final[key], want)
		}
	}

	// not asked for: skipped whatever the providers did, without their names
	o.Structure, o.Lyrics = false, false
	plan.Summary = false
	states, final = partStates(o, plan, providers.NewResults())
	for _, key := range []string{"struct", "lyrics", "genres", "mood", "sum"} {
		if !final[key] || states[key].Status != models.StatusSkipped || states[key].Providers != nil {
			t.Fatalf("%s = %+v (final %v)", key, states[key], final[key])
		}
	}
}

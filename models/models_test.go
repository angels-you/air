package models

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestOptionsDefaults(t *testing.T) {
	var o Options
	if err := json.Unmarshal([]byte(`{"profile":"basic"}`), &o); err != nil {
		t.Fatal(err)
	}

	if o.Profile != "basic" {
		t.Errorf("profile %q", o.Profile)
	}
	for name, v := range map[string]bool{
		"technical": o.Technical, "summary": o.Summary, "lyrics": o.Lyrics, "structure": o.Structure,
		"similar_artists": o.SimilarArtists, "similar_tracks": o.SimilarTracks,
		"audio_embeddings": o.AudioEmbeddings, "text_embeddings": o.TextEmbeddings, "fingerprint": o.Fingerprint,
	} {
		if !v {
			t.Errorf("%s must default to true", name)
		}
	}
	if o.Raw || o.Translate {
		t.Error("raw and translate default to false")
	}
}

func TestOptionsExplicitFalse(t *testing.T) {
	var o Options
	err := json.Unmarshal([]byte(`{"summary":false,"lyrics":false,"fingerprint":false,"raw":true,"max_cost":0.05,"exclude":["gemini"]}`), &o)
	if err != nil {
		t.Fatal(err)
	}

	if o.Summary || o.Lyrics || o.Fingerprint {
		t.Errorf("explicit false lost: %+v", o)
	}
	if !o.Technical || !o.Structure || !o.TextEmbeddings {
		t.Errorf("omitted flags must stay true: %+v", o)
	}
	if !o.Raw || o.MaxCost != 0.05 || len(o.Exclude) != 1 {
		t.Errorf("values: %+v", o)
	}

	if o.Wants(CapabilityDescription) || o.Wants(CapabilityLyrics) || o.Wants(CapabilityFingerprint) {
		t.Error("Wants must follow the flags")
	}
	if !o.Wants(CapabilityGenre) || !o.Wants(CapabilityTechnical) {
		t.Error("capabilities without a flag are always wanted")
	}

	if err := json.Unmarshal([]byte(`{"summary":"no"}`), &o); err == nil {
		t.Error("wrong type accepted")
	}
}

func TestJobOptionsOmitted(t *testing.T) {
	var j Job
	if err := json.Unmarshal([]byte(`{"job_id":"j","url":"https://x/y","options":{}}`), &j); err != nil {
		t.Fatal(err)
	}
	if !j.Options.Summary || !j.Options.Fingerprint {
		t.Errorf("empty options object: %+v", j.Options)
	}
}

func bigResult() *Result {
	return &Result{
		SchemaVersion: SchemaVersion, JobID: "j1", ID: 7, UID: 9, Status: StatusComplete, Profile: "standard",
		Created: 1, Started: 2, Finished: 3, ElapsedMS: 1000,
		Technical:  &Technical{},
		Summary:    &Summary{},
		Music:      &Music{Beats: []float64{0.5, 1}, Downbeats: []float64{0.5}},
		Lyrics:     &Lyrics{Segments: []LyricsSegment{{Text: "la", Words: []LyricsWord{{Word: "la"}}}}},
		Embeddings: []Embedding{{Type: EmbeddingAudio, Vector: []float32{1, 2}}},
		Providers: map[string]*ProviderState{
			"a": {Status: StatusComplete},
			"b": nil,
		},
		Debug: &Debug{Providers: map[string]*ProviderResult{
			"a": {Provider: "a", Raw: json.RawMessage(`{"x":1}`)},
		}},
		Report:   &ReportInfo{Model: "m"},
		Cost:     CostReport{Currency: "USD", Total: 0.01},
		Usage:    Usage{InputTokens: 10},
		Warnings: []string{"w"},
		Errors:   []*ProviderError{NewError(CodeTimeout, "t", true, nil)},
		Meta:     json.RawMessage(`{"k":1}`),
	}
}

func TestShrink(t *testing.T) {
	r := bigResult()
	if !r.Shrink() {
		t.Fatal("Shrink dropped nothing")
	}

	if r.Debug != nil {
		t.Error("debug kept")
	}
	if len(r.Providers) != 2 {
		t.Error("the providers block must stay")
	}
	if len(r.Music.Beats) != 0 || len(r.Music.Downbeats) != 0 || r.Music.Beats == nil {
		t.Errorf("beats: %v %v", r.Music.Beats, r.Music.Downbeats)
	}
	if r.Lyrics.Segments[0].Words != nil || r.Lyrics.Segments[0].Text != "la" {
		t.Error("words not dropped or text lost")
	}
	if len(r.Embeddings) != 1 || len(r.Embeddings[0].Vector) != 2 {
		t.Error("embeddings must stay whole")
	}
	if len(r.Warnings) != 2 {
		t.Errorf("warning: %v", r.Warnings)
	}

	if r.Shrink() {
		t.Error("second Shrink dropped something")
	}
	if len(r.Warnings) != 2 {
		t.Error("second Shrink added a warning")
	}
}

func TestStub(t *testing.T) {
	r := bigResult()
	ref := &ObjectRef{Bucket: "b", Name: "n", Size: 10, SHA256: "h"}

	s := r.Stub(ref)
	if s.JobID != "j1" || s.ID != 7 || s.UID != 9 || s.Status != StatusComplete || s.Object != ref || s.Cost.Total != 0.01 || s.Usage.InputTokens != 10 || s.Report == nil || len(s.Errors) != 1 {
		t.Errorf("stub head: %+v", s)
	}
	if s.Technical != nil || s.Summary != nil || s.Music != nil || s.Embeddings != nil || s.Providers != nil {
		t.Error("stub carries blocks")
	}
	if len(s.Warnings) != 2 || len(r.Warnings) != 1 {
		t.Errorf("stub warnings must be a copy: %v / %v", s.Warnings, r.Warnings)
	}

	data, _ := json.Marshal(s)
	if !strings.Contains(string(data), `"object":{"bucket":"b"`) {
		t.Errorf("stub json: %s", data)
	}
}

func TestErrors(t *testing.T) {
	e := NewError(CodeTimeout, "slow", true, errSentinel)
	if !strings.Contains(e.Error(), "timeout: slow") || e.Unwrap() != errSentinel {
		t.Errorf("error: %v", e)
	}
	data, _ := json.Marshal(e)
	if strings.Contains(string(data), "sentinel") {
		t.Error("cause published")
	}
	if AsError(nil) != nil || AsError(errSentinel).Code != CodeInternal || AsError(e) != e {
		t.Error("AsError")
	}
	if !StatusComplete.Useful() || !StatusPartial.Useful() || StatusFailed.Useful() {
		t.Error("Useful")
	}
}

type sentinel struct{}

func (sentinel) Error() string { return "sentinel cause" }

var errSentinel error = sentinel{}

// a job without an options object at all must get the defaults too: the
// Options.UnmarshalJSON hook alone runs only when the key is present.
func TestJobWithoutOptionsKey(t *testing.T) {
	var j Job
	if err := json.Unmarshal([]byte(`{"job_id":"j","url":"https://x/y"}`), &j); err != nil {
		t.Fatal(err)
	}
	if !j.Options.Summary {
		t.Fatal("a job without options must get the default flags (summary=true)")
	}
	if !j.Options.Fingerprint || !j.Options.Technical {
		t.Errorf("defaults: %+v", j.Options)
	}
}

// TestShrinkDebugFirst: the debug block alone is enough to drop, the
// frame level arrays stay.
func TestShrinkDebugFirst(t *testing.T) {
	r := &Result{Debug: &Debug{}, Music: &Music{Beats: []float64{1}}}
	if !r.Shrink() || r.Debug != nil || len(r.Music.Beats) != 0 {
		t.Fatalf("debug %v beats %v", r.Debug, r.Music.Beats)
	}

	r = &Result{Debug: &Debug{}}
	if !r.Shrink() || r.Debug != nil {
		t.Fatal("a report with only debug must shrink")
	}
}

func TestFirstError(t *testing.T) {
	r := &Result{Providers: map[string]*ProviderState{
		"b": {Status: StatusFailed, Error: NewError(CodeProviderError, "b broke", false, nil)},
		"a": {Status: StatusSkipped, Error: NewError(CodeBudgetExceeded, "no budget", false, nil)},
		"c": {Status: StatusTimeout, Error: NewError(CodeTimeout, "slow", true, nil)},
	}}
	if name, e := r.FirstError(); name != "b" || e.Code != CodeProviderError {
		t.Errorf("provider error: %s %v", name, e)
	}

	r.Errors = []*ProviderError{NewError(CodeInvalidJob, "bad", false, nil)}
	if name, e := r.FirstError(); name != "" || e.Code != CodeInvalidJob {
		t.Errorf("job error first: %s %v", name, e)
	}
}

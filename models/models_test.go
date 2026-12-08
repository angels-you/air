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

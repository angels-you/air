package models

import (
	"encoding/json"
	"sort"
)

// SchemaVersion of the report.
const SchemaVersion = 3

// MaxReportBytes is the default AIR gRPC client receive limit.
const MaxReportBytes = 64 << 20

// Result is the report of one job, made of independent blocks. It is not
// published as a whole: the job is answered by its parts (Messages,
// Complete; parts.go), each a cut of this report. The check page shows it
// and the service stores it to publish the parts again.
type Result struct {
	SchemaVersion int    `json:"schema_version"`
	JobID         string `json:"job_id"`
	ID            any    `json:"id"` // the track id of the job: an integer or a string
	UID           int64  `json:"uid"`
	Status        Status `json:"status"` // complete, partial, failed, cancelled
	Profile       string `json:"profile"`

	Created   int64 `json:"created"`  // unix seconds of the job
	Started   int64 `json:"started"`  // unix seconds
	Finished  int64 `json:"finished"` // unix seconds
	ElapsedMS int64 `json:"elapsed_ms"`

	Summary        *Summary        `json:"summary"`
	Music          *Music          `json:"music"`
	Structure      []Section       `json:"structure"`
	Lyrics         *Lyrics         `json:"lyrics"`
	Technical      *Technical      `json:"technical"`
	SimilarArtists []SimilarArtist `json:"similar_artists"`
	SimilarTracks  []SimilarTrack  `json:"similar_tracks"`
	Recognition    []*Recognition  `json:"recognition"`
	Metadata       map[string]any  `json:"metadata"` // catalog data: musicbrainz, ...
	Embeddings     []Embedding     `json:"embeddings"`
	Fingerprints   []Fingerprint   `json:"fingerprints"`

	Provenance map[string]Provenance     `json:"provenance"`
	Providers  map[string]*ProviderState `json:"providers"`
	Report     *ReportInfo               `json:"report,omitempty"`

	// Parts are the messages the report was published in (NATS_RESULT_*),
	// by key: the part, vectors.audio and vectors.text
	Parts map[string]*PartState `json:"parts,omitempty"`

	Cost  CostReport `json:"cost"`
	Usage Usage      `json:"usage"`

	Warnings []string         `json:"warnings"`
	Errors   []*ProviderError `json:"errors"` // job level only; provider failures are in providers

	Meta json.RawMessage `json:"meta,omitempty"`

	// Debug is the diagnostics, present only when options.debug is set
	Debug *Debug `json:"debug,omitempty"`

	// Retryable: a failed job worth another delivery (a network failure
	// before any paid analysis); never published
	Retryable bool `json:"-"`

	// Large: the embeddings exceed EMBEDDINGS_MAX_INLINE_BYTES; the vectors
	// part goes through the object store whatever its size; never published
	Large bool `json:"-"`
}

// UnmarshalJSON keeps the track id exact (ParseID).
func (a *Result) UnmarshalJSON(data []byte) error {
	type plain Result

	var v struct {
		plain
		Recognition Recognitions `json:"recognition"`
	}
	err := json.Unmarshal(data, &v)
	if err != nil {
		return err
	}

	*a = Result(v.plain)
	a.Recognition = list(v.Recognition)
	a.ID = IDOf(data)

	return nil
}

// FirstError is the main error of a failed report: the first job level
// error, else the error of the first failed provider by name (then
// provider is its name). It is nil without any.
func (a *Result) FirstError() (provider string, err *ProviderError) {
	for _, e := range a.Errors {
		if e != nil {
			return "", e
		}
	}

	names := make([]string, 0, len(a.Providers))
	for name := range a.Providers {
		names = append(names, name)
	}
	sort.Strings(names)

	for _, name := range names {
		p := a.Providers[name]
		if p != nil && p.Error != nil && (p.Status == StatusFailed || p.Status == StatusTimeout) {
			return name, p.Error
		}
	}

	return "", nil
}

// ProviderState is the compact state of one provider in the report; the
// full result is in debug.providers.
type ProviderState struct {
	Tags      *Tags          `json:"tags,omitempty"` // Runpod CLAP rankings, distinct from the summary genres
	Status    Status         `json:"status"`
	Model     string         `json:"model,omitempty"`
	ElapsedMS int64          `json:"elapsed_ms"`
	Reused    bool           `json:"reused,omitempty"` // taken from a previous delivery, not paid again
	Warnings  []string       `json:"warnings,omitempty"`
	Error     *ProviderError `json:"error,omitempty"`
}

// State is the compact state of a provider result.
func (a *ProviderResult) State() *ProviderState {
	state := &ProviderState{Status: a.Status, Model: a.Model, ElapsedMS: a.ElapsedMS, Reused: a.Reused, Warnings: a.Warnings, Error: a.Error}
	if (a.Provider == "clap" || a.Provider == RunpodBundle) && a.Kind == KindAPI && a.Status.Useful() && a.Out != nil && !a.Out.Tags.Empty() {
		state.Tags = a.Out.Tags
	}
	return state
}

// Debug is the diagnostics of a report: the full provider results and the
// readings the report block did not choose. It never holds the value of a
// report block twice.
type Debug struct {
	Providers          map[string]*ProviderResult `json:"providers"`
	BPMCandidates      []BPMReading               `json:"bpm_candidates,omitempty"`
	KeyReadings        []map[string]any           `json:"key_readings,omitempty"`
	FeatureReadings    map[string]Value           `json:"feature_readings,omitempty"`
	LyricsAlternatives []Lyrics                   `json:"lyrics_alternatives,omitempty"`
	Analyzed           []AnalyzedSegment          `json:"analyzed,omitempty"`
}

// Provenance names the source of one value of the report.
type Provenance struct {
	Provider string   `json:"provider"`
	Method   string   `json:"method,omitempty"`
	Sources  []string `json:"sources,omitempty"`
	Model    string   `json:"model,omitempty"`
}

// ReportInfo tells which prompt, schema and model made the summary.
type ReportInfo struct {
	PromptVersion string `json:"prompt_version"`
	PromptSHA256  string `json:"prompt_sha256"`
	SchemaVersion string `json:"schema_version"`
	SchemaSHA256  string `json:"schema_sha256"`
	Model         string `json:"model"`
	ResponseID    string `json:"response_id,omitempty"`
	Language      string `json:"language"`
	AppVersion    string `json:"app_version"`
}

// ObjectRef points at a part of a report stored in the NATS Object Store.
type ObjectRef struct {
	Bucket string `json:"bucket"`
	Name   string `json:"name"`
	Size   int64  `json:"size"`   // bytes
	SHA256 string `json:"sha256"` // of the stored JSON
}

// Progress is one optional event on NATS_PROGRESS or AnalyzeWithProgress.
type Progress struct {
	JobID             string `json:"job_id"`
	ID                any    `json:"id"` // the track id of the job
	Stage             string `json:"stage"`
	Progress          int    `json:"progress"` // 0..100, monotonic
	ProvidersTotal    int    `json:"providers_total"`
	ProvidersComplete int    `json:"providers_complete"`
	ProvidersFailed   int    `json:"providers_failed"`
	Updated           int64  `json:"updated"` // unix seconds
}

// UnmarshalJSON keeps the track id exact (ParseID).
func (a *Progress) UnmarshalJSON(data []byte) error {
	type plain Progress

	var v plain
	err := json.Unmarshal(data, &v)
	if err != nil {
		return err
	}

	*a = Progress(v)
	a.ID = IDOf(data)

	return nil
}

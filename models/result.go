package models

import "encoding/json"

// SchemaVersion of the report.
const SchemaVersion = 1

// Result is the report of one job (NATS_OUT), made of independent blocks.
type Result struct {
	SchemaVersion int    `json:"schema_version"`
	JobID         string `json:"job_id"`
	ID            int64  `json:"id"`
	UID           int64  `json:"uid"`
	Status        Status `json:"status"` // complete, partial, failed, cancelled
	Profile       string `json:"profile"`
	Kind          string `json:"kind"` // music_report, or technical_analysis without a summary

	Created   int64 `json:"created"`  // unix seconds of the job
	Started   int64 `json:"started"`  // unix seconds
	Finished  int64 `json:"finished"` // unix seconds
	ElapsedMS int64 `json:"elapsed_ms"`

	Technical      *Technical      `json:"technical"`
	Music          *Music          `json:"music"`
	Summary        *Summary        `json:"summary"`
	Lyrics         *Lyrics         `json:"lyrics"`
	Structure      []Section       `json:"structure"`
	Highlights     []Highlight     `json:"highlights"`
	SimilarArtists []SimilarArtist `json:"similar_artists"`
	SimilarTracks  []SimilarTrack  `json:"similar_tracks"`
	Embeddings     []Embedding     `json:"embeddings"`
	Fingerprints   []Fingerprint   `json:"fingerprints"`
	Recognition    *Recognition    `json:"recognition"`
	Metadata       map[string]any  `json:"metadata"`

	Analyzed   []AnalyzedSegment          `json:"analyzed,omitempty"`
	Provenance map[string]Provenance      `json:"provenance"`
	Providers  map[string]*ProviderResult `json:"providers"`
	Report     *ReportInfo                `json:"report,omitempty"`

	Cost  CostReport `json:"cost"`
	Usage Usage      `json:"usage"`

	Warnings []string         `json:"warnings"`
	Errors   []*ProviderError `json:"errors"`

	Meta json.RawMessage `json:"meta,omitempty"`

	// Object is set instead of the blocks when the report is too big for
	// a NATS message: the full report is in the NATS Object Store
	Object *ObjectRef `json:"object,omitempty"`

	// Retryable: a failed job worth another delivery (a network failure
	// before any paid analysis); never published
	Retryable bool `json:"-"`

	// Large: the embeddings exceed EMBEDDINGS_MAX_INLINE_BYTES; the report
	// goes through the object store whatever its size; never published
	Large bool `json:"-"`
}

// Shrink drops the optional heavy parts (spec 29): raw provider answers
// and frame level arrays (beats, downbeats, lyric words). Embeddings and
// required blocks stay whole. It reports whether anything was dropped.
func (a *Result) Shrink() bool {
	dropped := false

	for _, p := range a.Providers {
		if p != nil && len(p.Raw) > 0 {
			p.Raw, dropped = nil, true
		}
	}

	if a.Music != nil && (len(a.Music.Beats) > 0 || len(a.Music.Downbeats) > 0) {
		a.Music.Beats, a.Music.Downbeats, dropped = []float64{}, []float64{}, true
	}

	if a.Lyrics != nil {
		for i := range a.Lyrics.Segments {
			if len(a.Lyrics.Segments[i].Words) > 0 {
				a.Lyrics.Segments[i].Words, dropped = nil, true
			}
		}
	}

	if dropped {
		a.Warnings = append(a.Warnings, "raw answers and frame level arrays were dropped to fit the NATS payload limit")
	}

	return dropped
}

// Stub is the head of the report with a reference to the full report in
// the object store: ids, status, timing, cost, usage, warnings, errors.
func (a *Result) Stub(ref *ObjectRef) *Result {
	return &Result{
		SchemaVersion: a.SchemaVersion, JobID: a.JobID, ID: a.ID, UID: a.UID,
		Status: a.Status, Profile: a.Profile, Kind: a.Kind,
		Created: a.Created, Started: a.Started, Finished: a.Finished, ElapsedMS: a.ElapsedMS,
		Report: a.Report, Cost: a.Cost, Usage: a.Usage,
		Warnings: append(append([]string{}, a.Warnings...), "the report is larger than the NATS payload limit: read it from the object store"),
		Errors:   a.Errors, Meta: a.Meta, Object: ref,
	}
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

// ObjectRef points at a report stored in the NATS Object Store.
type ObjectRef struct {
	Bucket string `json:"bucket"`
	Name   string `json:"name"`
	Size   int64  `json:"size"`   // bytes
	SHA256 string `json:"sha256"` // of the stored JSON
}

// Progress is one optional progress event (NATS_PROGRESS).
type Progress struct {
	JobID             string `json:"job_id"`
	ID                int64  `json:"id"`
	Stage             string `json:"stage"`
	Progress          int    `json:"progress"` // 0..100, monotonic
	ProvidersTotal    int    `json:"providers_total"`
	ProvidersComplete int    `json:"providers_complete"`
	ProvidersFailed   int    `json:"providers_failed"`
	Updated           int64  `json:"updated"` // unix seconds
}

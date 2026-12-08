package models

import (
	"encoding/json"
	"errors"
	"fmt"
)

// Capability is one kind of result a provider can give.
type Capability string

const (
	CapabilityTechnical      Capability = "technical"
	CapabilityMetadata       Capability = "metadata"
	CapabilityGenre          Capability = "genre"
	CapabilityMood           Capability = "mood"
	CapabilityVocals         Capability = "vocals"
	CapabilityLyrics         Capability = "lyrics"
	CapabilityInstruments    Capability = "instruments"
	CapabilityTempo          Capability = "tempo"
	CapabilityHarmony        Capability = "harmony"
	CapabilityStructure      Capability = "structure"
	CapabilityDescription    Capability = "description"
	CapabilitySimilarArtists Capability = "similar_artists"
	CapabilitySimilarTracks  Capability = "similar_tracks"
	CapabilityAudioEmbedding Capability = "audio_embedding"
	CapabilityTextEmbedding  Capability = "text_embedding"
	CapabilityFingerprint    Capability = "fingerprint"
	CapabilitySeparation     Capability = "separation"
	CapabilityRecognition    Capability = "recognition"
	CapabilityCondense       Capability = "condense" // the cut list of a version without repeats, for other providers
)

// Kind is where a provider runs.
type Kind string

const (
	KindLocal  Kind = "local"  // inside Music Angels infrastructure
	KindAPI    Kind = "api"    // an external service
	KindHybrid Kind = "hybrid" // a cloud api or a local endpoint
)

// Status of a provider or a job.
type Status string

const (
	StatusPending     Status = "pending"
	StatusRunning     Status = "running"
	StatusComplete    Status = "complete"
	StatusPartial     Status = "partial"
	StatusFailed      Status = "failed"
	StatusTimeout     Status = "timeout"
	StatusSkipped     Status = "skipped"
	StatusDisabled    Status = "disabled"
	StatusUnavailable Status = "unavailable"
	StatusCancelled   Status = "cancelled" // jobs only
)

// Useful reports whether a provider status carries results.
func (a Status) Useful() bool {
	return a == StatusComplete || a == StatusPartial
}

// ProviderError is a provider or job failure with a stable code.
type ProviderError struct {
	Code      string `json:"code"`
	Message   string `json:"message"`
	Retryable bool   `json:"retryable"`

	cause error // never published
}

// NewError is an error with code and message; cause stays private.
func NewError(code, message string, retryable bool, cause error) *ProviderError {
	return &ProviderError{Code: code, Message: message, Retryable: retryable, cause: cause}
}

// Error is code: message.
func (a *ProviderError) Error() string {
	if a.cause != nil {
		return fmt.Sprintf("%s: %s: %v", a.Code, a.Message, a.cause)
	}

	return a.Code + ": " + a.Message
}

// Unwrap is the cause.
func (a *ProviderError) Unwrap() error {
	return a.cause
}

// AsError is err as *ProviderError; anything else is internal_error.
func AsError(err error) *ProviderError {
	if err == nil {
		return nil
	}

	var e *ProviderError
	if errors.As(err, &e) {
		return e
	}

	return NewError(CodeInternal, "internal error", false, err)
}

// The error codes of AIR.
const (
	CodeInvalidJob          = "invalid_job"
	CodeSourceNotAllowed    = "source_not_allowed"
	CodeSourceUnavailable   = "source_unavailable"
	CodeSourceExpired       = "source_url_expired"
	CodeDownloadTimeout     = "download_timeout"
	CodeFileTooLarge        = "file_too_large"
	CodeSizeMismatch        = "size_mismatch"
	CodeInvalidAudio        = "invalid_audio"
	CodeTooLong             = "too_long"
	CodeNoVocals            = "no_vocals"
	CodeTooShort            = "too_short"
	CodeUnsupportedFormat   = "unsupported_format"
	CodeConversionFailed    = "conversion_failed"
	CodeTimeout             = "timeout"
	CodeCancelled           = "cancelled"
	CodeRateLimited         = "rate_limited"
	CodeInvalidCredentials  = "invalid_credentials"
	CodeMissingCredentials  = "missing_credentials"
	CodeInsufficientCredits = "insufficient_credits"
	CodeForbidden           = "forbidden"
	CodeProviderError       = "provider_error"
	CodeProviderUnavailable = "provider_unavailable"
	CodeBadResponse         = "bad_response"
	CodeAmbiguousRequest    = "ambiguous_request"
	CodeRefusal             = "refusal"
	CodeIncomplete          = "incomplete_response"
	CodeSchemaViolation     = "schema_violation"
	CodeInvalidEmbedding    = "invalid_embedding"
	CodeProviderDisabled    = "provider_disabled"
	CodeNotImplemented      = "integration_unavailable"
	CodeBudgetExceeded      = "budget_exceeded"
	CodePriceUnknown        = "price_unknown"
	CodeDependencyFailed    = "dependency_failed"
	CodeNotRequested        = "not_requested"
	CodeNoInput             = "no_input"
	CodePayloadTooLarge     = "payload_too_large"
	CodeStorageUnavailable  = "storage_unavailable"
	CodeModelUnavailable    = "model_unavailable"
	CodeInternal            = "internal_error"
)

// AnalyzedSegment is one part of the track a provider listened to.
type AnalyzedSegment struct {
	Start float64 `json:"start"` // seconds from the start of the track
	End   float64 `json:"end"`   // seconds
	Label string  `json:"label,omitempty"`
}

// ProviderResult is the normalized result of one provider. The typed
// outputs (json "-") are merged by the aggregator into the report blocks;
// the published part is the provider block of the report.
type ProviderResult struct {
	Provider string `json:"provider"`
	Kind     Kind   `json:"kind"`
	Adapter  string `json:"adapter_version"`
	Model    string `json:"model"`
	Version  string `json:"model_version"`
	Status   Status `json:"status"`

	Started   int64 `json:"started"`  // unix milliseconds
	Finished  int64 `json:"finished"` // unix milliseconds
	ElapsedMS int64 `json:"elapsed_ms"`
	Attempts  int   `json:"attempts"`
	Reused    bool  `json:"reused,omitempty"` // taken from a previous delivery, not paid again

	AudioSeconds *float64          `json:"audio_seconds"` // seconds of audio processed
	Segments     []AnalyzedSegment `json:"segments,omitempty"`

	Features map[string]any  `json:"features,omitempty"`
	Data     map[string]any  `json:"data,omitempty"`
	Raw      json.RawMessage `json:"raw,omitempty"`

	Usage *Usage `json:"usage,omitempty"`
	Cost  *Cost  `json:"cost,omitempty"`

	Warnings []string       `json:"warnings,omitempty"`
	Error    *ProviderError `json:"error,omitempty"`

	// typed outputs for the aggregator
	Out *Outputs `json:"-"`
}

// Outputs are the typed results a provider may give.
type Outputs struct {
	Technical      *Technical        `json:"technical,omitempty"`
	Tags           *Tags             `json:"tags,omitempty"`
	Lyrics         *Lyrics           `json:"lyrics,omitempty"`
	Structure      []Section         `json:"structure,omitempty"`
	Beats          []float64         `json:"beats,omitempty"`
	Downbeats      []float64         `json:"downbeats,omitempty"`
	SimilarArtists []SimilarArtist   `json:"similar_artists,omitempty"`
	SimilarTracks  []SimilarTrack    `json:"similar_tracks,omitempty"`
	Embeddings     []Embedding       `json:"embeddings,omitempty"`
	Fingerprints   []Fingerprint     `json:"fingerprints,omitempty"`
	Recognition    *Recognition      `json:"recognition,omitempty"`
	Metadata       map[string]any    `json:"metadata,omitempty"`
	Description    string            `json:"description,omitempty"` // free text of an audio model
	Summary        *Summary          `json:"summary,omitempty"`     // openai_summary only
	Cut            *CutList          `json:"cut,omitempty"`         // condense only: read by other providers, not a report block
	Artifacts      map[string]string `json:"-"`                     // local paths (stems): never published
}

// Ensure returns the outputs, made on first use.
func (a *ProviderResult) Ensure() *Outputs {
	if a.Out == nil {
		a.Out = &Outputs{}
	}

	return a.Out
}

// Warn adds a warning.
func (a *ProviderResult) Warn(format string, args ...any) {
	a.Warnings = append(a.Warnings, fmt.Sprintf(format, args...))
}

// Tag is one label with an optional provider score.
type Tag struct {
	Label     string   `json:"label"`
	Score     *float64 `json:"score"`
	ScoreType string   `json:"score_type,omitempty"` // probability, cosine_similarity_softmax, rank, ...
}

// Tags are the classification results of a provider.
type Tags struct {
	Genres      []Tag `json:"genres,omitempty"`
	Subgenres   []Tag `json:"subgenres,omitempty"`
	Moods       []Tag `json:"moods,omitempty"`
	Instruments []Tag `json:"instruments,omitempty"`
	Vocals      []Tag `json:"vocals,omitempty"`
	Activities  []Tag `json:"activities,omitempty"`
	Eras        []Tag `json:"eras,omitempty"`
	Other       []Tag `json:"other,omitempty"`
}

// Empty reports tags without any label.
func (a *Tags) Empty() bool {
	return a == nil || len(a.Genres)+len(a.Subgenres)+len(a.Moods)+len(a.Instruments)+len(a.Vocals)+len(a.Activities)+len(a.Eras)+len(a.Other) == 0
}

// Package models holds the JSON models of AIR: the job that comes from
// NATS, the report that goes back, and the normalized result of every
// provider. Units are part of every field name or comment; an unknown
// value is null, never 0.
package models

import (
	"encoding/json"
	"strings"
)

// Structure analyzers in the AIR fallback chain.
const (
	SongFormer    = "songformer"
	StructureGPT  = "structure-gpt"
	StructureMath = "structure-math"
)

// StructureOrder keeps report and clip selection consistent.
var StructureOrder = []string{SongFormer, StructureGPT, StructureMath}

// Job is one analysis request (NATS_IN).
type Job struct {
	JobID      string  `json:"job_id"`
	ID         any     `json:"id"` // the track id of the caller, an integer or a string: echoed in every result
	UID        int64   `json:"uid"`
	URL        string  `json:"url,omitempty"` // presigned: never logged, never sent to a provider
	Ext        string  `json:"ext"`
	MIME       string  `json:"mime"`
	Size       int64   `json:"size"` // bytes, 0: unknown
	Artist     string  `json:"artist"`
	Title      string  `json:"title"`
	Album      string  `json:"album"`
	ISRC       string  `json:"isrc"`
	Unreleased bool    `json:"unreleased"`
	Created    int64   `json:"created"` // unix seconds
	Options    Options `json:"options"`

	// Waveform is Bee Result.Waveform: uniform peak bytes, 0..255.
	Waveform []byte `json:"waveform,omitempty"`

	// Technical are measurements made earlier by Bee for the same file;
	// reused only when their sha256 matches the downloaded file
	Technical *Technical `json:"technical,omitempty"`

	Meta json.RawMessage `json:"meta,omitempty"` // echoed back as is
}

// UnmarshalJSON starts from the default options: a job without an
// "options" key asks for everything, like one with "options":{}.
func (a *Job) UnmarshalJSON(data []byte) error {
	type plain Job

	v := plain{Options: DefaultOptions()}
	err := json.Unmarshal(data, &v)
	if err != nil {
		return err
	}

	*a = Job(v)
	a.ID = IDOf(data)

	return nil
}

// WaveformOnly identifies a standalone structure job without an audio source.
func (a *Job) WaveformOnly() bool {
	o := a.Options
	return a.URL == "" && o.Structure && len(o.Providers) == 1 && (o.Providers[0] == StructureMath || o.Providers[0] == StructureGPT) &&
		len(a.Waveform) > 0 && a.Technical != nil && a.Technical.Duration != nil && *a.Technical.Duration > 0
}

// Released is the opposite of Unreleased.
func (a *Job) Released() bool {
	return !a.Unreleased
}

// HasISRC reports a usable ISRC.
func (a *Job) HasISRC() bool {
	return len(strings.TrimSpace(a.ISRC)) == 12
}

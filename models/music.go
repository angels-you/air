package models

import "github.com/angels-you/air/models/section"

// Music are the objective and algorithmic characteristics. Every value
// names its provider in the report provenance; scales of different
// providers are never mixed.
type Music struct {
	BPM           *float64     `json:"bpm"` // beats per minute
	BPMConfidence *float64     `json:"bpm_confidence"`
	BPMCandidates []BPMReading `json:"bpm_candidates,omitempty"`
	Key           *string      `json:"key"`   // C, C#, ... B
	Scale         *string      `json:"scale"` // major, minor
	Camelot       *string      `json:"camelot"`
	TimeSignature *string      `json:"time_signature"`

	Beats     []float64 `json:"beats"`     // seconds
	Downbeats []float64 `json:"downbeats"` // seconds
	Chords    []Chord   `json:"chords"`
	Structure []Section `json:"structure"`

	Features Features         `json:"features"`
	Spectral Spectral         `json:"spectral"`
	Rhythm   map[string]any   `json:"rhythm"`
	Harmony  map[string]any   `json:"harmony"`
	Melody   map[string]any   `json:"melody"`
	Stems    map[string]any   `json:"stems,omitempty"`
	Sources  map[string]Value `json:"sources,omitempty"` // every provider reading of the features
}

// BPMReading is one provider tempo; Relation tells how it relates to the
// chosen value (same, half, double): never averaged.
type BPMReading struct {
	Provider string  `json:"provider"`
	BPM      float64 `json:"bpm"`
	Relation string  `json:"relation"` // same, half_time, double_time, different
}

// Features are 0..1 descriptors on the Spotify-like scale; each comes
// from one provider (provenance), never an average of scales.
type Features struct {
	Energy           *float64 `json:"energy"`
	Danceability     *float64 `json:"danceability"`
	Acousticness     *float64 `json:"acousticness"`
	Instrumentalness *float64 `json:"instrumentalness"`
	Valence          *float64 `json:"valence"`
	Speechiness      *float64 `json:"speechiness"`
	Liveness         *float64 `json:"liveness"`
}

// Spectral are mean spectral descriptors.
type Spectral struct {
	Centroid  *float64 `json:"centroid"`  // Hz
	Bandwidth *float64 `json:"bandwidth"` // Hz
	Rolloff   *float64 `json:"rolloff"`   // Hz
	Flatness  *float64 `json:"flatness"`  // 0..1
}

// Chord is one chord span.
type Chord struct {
	Start float64 `json:"start"` // seconds
	End   float64 `json:"end"`   // seconds
	Chord string  `json:"chord"`
}

// Section is one part of the structure.
type Section struct {
	Start      float64      `json:"start"` // seconds
	End        float64      `json:"end"`   // seconds
	Label      section.Type `json:"label"` // intro, verse, chorus, bridge, outro, instrumental, ...
	Confidence *float64     `json:"confidence"`
	Provider   string       `json:"provider,omitempty"`
}

// Value is one provider reading of a value.
type Value struct {
	Provider string `json:"provider"`
	Value    any    `json:"value"`
	Scale    string `json:"scale,omitempty"`
}

// Highlight is a notable moment.
type Highlight struct {
	Start    float64      `json:"start"` // seconds
	End      float64      `json:"end"`   // seconds
	Label    section.Type `json:"label"`
	Reason   string       `json:"reason,omitempty"`
	Provider string       `json:"provider,omitempty"`
}

// Recognition is the identification of a released recording.
type Recognition struct {
	Matched     bool              `json:"matched"`
	Artist      string            `json:"artist,omitempty"`
	Title       string            `json:"title,omitempty"`
	Album       string            `json:"album,omitempty"`
	ReleaseDate string            `json:"release_date,omitempty"`
	Label       string            `json:"label,omitempty"`
	ISRC        string            `json:"isrc,omitempty"`
	UPC         string            `json:"upc,omitempty"`
	Score       *float64          `json:"score"`
	ScoreType   string            `json:"score_type,omitempty"`
	Offset      *float64          `json:"offset"` // seconds into the reference recording
	IDs         map[string]string `json:"ids,omitempty"`
	Links       map[string]string `json:"links,omitempty"`
	Provider    string            `json:"provider,omitempty"`
	Matches     []Recognition     `json:"matches,omitempty"` // every provider result
}

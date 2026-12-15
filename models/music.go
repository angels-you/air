package models

import "github.com/angels-you/air/models/section"

// Music are the objective and algorithmic characteristics. Every value
// names its provider in the report provenance; scales of different
// providers are never mixed.
type Music struct {
	BPM           *float64 `json:"bpm"` // beats per minute
	BPMConfidence *float64 `json:"bpm_confidence"`
	Key           *string  `json:"key"`   // C, C#, ... B
	Scale         *string  `json:"scale"` // major, minor
	Camelot       *string  `json:"camelot"`
	// the beat grid of the structure analyzer (allinone); not in the tone
	// part of a report: the struct part has it
	TimeSignature *string   `json:"time_signature,omitempty"`
	Beats         []float64 `json:"beats,omitempty"`     // seconds
	Downbeats     []float64 `json:"downbeats,omitempty"` // seconds

	Features Features       `json:"features"`
	Spectral Spectral       `json:"spectral"`
	Rhythm   map[string]any `json:"rhythm"`
	Harmony  map[string]any `json:"harmony"`
	Melody   map[string]any `json:"melody"`
	Stems    map[string]any `json:"stems,omitempty"`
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

// Methods identify the evidence behind a recognition candidate.
const (
	MethodAudioFingerprint = "audio_fingerprint"
	MethodLyricsInference  = "lyrics_inference"
)

// Recognition is one candidate from one provider. Lyrics alone cannot
// identify a particular recording of the song.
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
	Method      string            `json:"method,omitempty"`
}

package models

// Embedding types: separate vector spaces, never compared across types,
// providers or models.
const (
	EmbeddingAudio         = "audio"
	EmbeddingAudioSegments = "audio_segments"
	EmbeddingDescription   = "description"
	EmbeddingLyrics        = "lyrics"
	EmbeddingMood          = "mood"
	EmbeddingSearch        = "search"
)

// Audio reports a vector of the audio itself, not of a text.
func (a Embedding) Audio() bool {
	return a.Type == EmbeddingAudio || a.Type == EmbeddingAudioSegments
}

// Embedding is one vector with everything needed to compare it only with
// vectors of the same space.
type Embedding struct {
	Type        string           `json:"type"`
	Provider    string           `json:"provider"`
	Model       string           `json:"model"`
	Version     string           `json:"version"`
	Dimensions  int              `json:"dimensions"`
	Normalized  *bool            `json:"normalized"`
	Aggregation string           `json:"aggregation,omitempty"` // mean_pooling, none
	Segments    int              `json:"segments,omitempty"`
	Segment     *AnalyzedSegment `json:"segment,omitempty"`
	SourceHash  string           `json:"source_hash"`          // sha256 of the audio file
	Input       string           `json:"input,omitempty"`      // condensed: the model heard the track without its repeats; empty: the track or the segment as it is
	InputHash   string           `json:"input_hash,omitempty"` // sha256 of the embedded text
	Space       string           `json:"space"`                // provider/model/version/type: equal spaces compare
	Vector      []float32        `json:"vector"`
}

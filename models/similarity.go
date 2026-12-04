package models

// Similarity methods: acoustic results and model suggestions are never
// mixed without this mark.
const (
	MethodAudioSimilarity       = "audio_similarity"
	MethodEmbeddingSimilarity   = "embedding_similarity"
	MethodMetadataSimilarity    = "metadata_similarity"
	MethodCatalogRecommendation = "catalog_recommendation"
	MethodStyleInference        = "style_inference"
)

// SimilarArtist is one similar artist with its source and method.
type SimilarArtist struct {
	Name      string            `json:"name"`
	Score     *float64          `json:"score"`      // provider score, null for style_inference
	ScoreType *string           `json:"score_type"` // what the score means
	Reason    string            `json:"reason"`
	Method    string            `json:"method"`
	Provider  string            `json:"provider"`
	Providers []string          `json:"providers,omitempty"` // after deduplication
	IDs       map[string]string `json:"ids"`                 // only identifiers a catalog returned
}

// SimilarTrack is one similar recording with its source and method.
type SimilarTrack struct {
	Artist    string            `json:"artist"`
	Title     string            `json:"title"`
	Album     string            `json:"album"`
	ISRC      string            `json:"isrc"`
	Score     *float64          `json:"score"`
	ScoreType *string           `json:"score_type"`
	Reason    string            `json:"reason"`
	Method    string            `json:"method"`
	Provider  string            `json:"provider"`
	Providers []string          `json:"providers,omitempty"`
	Verified  bool              `json:"verified"` // existence confirmed by a catalog
	IDs       map[string]string `json:"ids"`
	Links     map[string]string `json:"links"`
}

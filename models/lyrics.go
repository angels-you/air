package models

// Lyrics are the transcribed words, apart from the summary. Lyrics are
// never completed by a model.
type Lyrics struct {
	Available     bool            `json:"available"`
	Language      string          `json:"language"`
	Languages     []string        `json:"languages"`
	Text          string          `json:"text"`
	Translation   string          `json:"translation"`
	Summary       string          `json:"summary"`
	Topics        []string        `json:"topics"`
	Keywords      []string        `json:"keywords"`
	Sentiment     *string         `json:"sentiment"`
	Explicit      *bool           `json:"explicit"`
	ExplicitWords []string        `json:"explicit_words"`
	Confidence    *float64        `json:"confidence"` // 0..1, provider specific
	LanguageProb  *float64        `json:"language_probability"`
	Segments      []LyricsSegment `json:"segments"`
	Provider      string          `json:"provider"`
	Model         string          `json:"model"`
	Source        string          `json:"source"` // vocals or original

	// Alternatives are the other transcriptions, kept as they came
	Alternatives []Lyrics `json:"alternatives,omitempty"`
}

// LyricsSegment is one timed line.
type LyricsSegment struct {
	Start float64      `json:"start"` // seconds
	End   float64      `json:"end"`   // seconds
	Text  string       `json:"text"`
	Words []LyricsWord `json:"words,omitempty"`
}

// LyricsWord is one timed word.
type LyricsWord struct {
	Start       float64  `json:"start"`
	End         float64  `json:"end"`
	Word        string   `json:"word"`
	Probability *float64 `json:"probability"`
}

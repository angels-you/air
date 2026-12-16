package models

import "encoding/json"

// RunpodBundle names the four-model GPU provider and its standalone profile.
const RunpodBundle = "runpod_bundle"

// Options of one job. Every flag is true when omitted: a job asks for
// less, never for what the configuration forbids.
type Options struct {
	Profile   string   `json:"profile"`   // runpod, runpod_bundle, technical, local, basic, standard, advanced, full, custom
	Providers []string `json:"providers"` // empty: every allowed provider of the profile
	Exclude   []string `json:"exclude"`   // removed from this job

	Technical       bool `json:"technical"`
	Summary         bool `json:"summary"`
	Lyrics          bool `json:"lyrics"`
	Structure       bool `json:"structure"`
	SimilarArtists  bool `json:"similar_artists"`
	SimilarTracks   bool `json:"similar_tracks"`
	AudioEmbeddings bool `json:"audio_embeddings"`
	TextEmbeddings  bool `json:"text_embeddings"`
	Fingerprint     bool `json:"fingerprint"`
	Raw             bool `json:"raw"`       // raw provider answers; published only with debug
	Debug           bool `json:"debug"`     // the debug block of the report; false when omitted
	Translate       bool `json:"translate"` // lyrics translation into REPORT_LANGUAGE

	MaxCost  float64 `json:"max_cost"` // USD, 0: REPORT_MAX_COST
	Language string  `json:"language"` // of the descriptions, empty: REPORT_LANGUAGE
}

// DefaultOptions are the options of a job without options.
func DefaultOptions() Options {
	return Options{
		Technical:       true,
		Summary:         true,
		Lyrics:          true,
		Structure:       true,
		SimilarArtists:  true,
		SimilarTracks:   true,
		AudioEmbeddings: true,
		TextEmbeddings:  true,
		Fingerprint:     true,
	}
}

// UnmarshalJSON keeps the defaults of the omitted flags.
func (a *Options) UnmarshalJSON(data []byte) error {
	type plain Options

	v := plain(DefaultOptions())
	err := json.Unmarshal(data, &v)
	if err != nil {
		return err
	}

	*a = Options(v)
	return nil
}

// Wants reports whether a capability is asked for by the flags; the
// capabilities without a flag are always wanted.
func (a *Options) Wants(c Capability) bool {
	switch c {
	case CapabilityTechnical:
		return a.Technical
	case CapabilityLyrics:
		return a.Lyrics
	case CapabilityStructure:
		return a.Structure
	case CapabilitySimilarArtists:
		return a.SimilarArtists
	case CapabilitySimilarTracks:
		return a.SimilarTracks
	case CapabilityAudioEmbedding:
		return a.AudioEmbeddings
	case CapabilityTextEmbedding:
		return a.TextEmbeddings
	case CapabilityFingerprint:
		return a.Fingerprint
	case CapabilityDescription:
		return a.Summary
	}

	return true
}

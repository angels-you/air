package providers

import "github.com/angels-you/air/models"

// PendingConfig are the keys of an integration that is not available
// yet (<NAME>_ENABLED, <NAME>_API_KEY, <NAME>_BASE_URL).
type PendingConfig struct {
	Enabled bool   `env:"ENABLED"`
	APIKey  string `env:"API_KEY"`
	BaseURL string `env:"BASE_URL"`
}

// The integrations of the specification without a verified public api
// at the time of writing (see PROVIDERS.md).

// NewCyanite is the connection point of Cyanite (GraphQL, async upload,
// webhooks): result field names need the schema of a contracted account.
func NewCyanite(cfg PendingConfig) *Pending {
	return &Pending{
		ID: "cyanite", On: cfg.Enabled,
		Caps: []models.Capability{
			models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments, models.CapabilityVocals,
			models.CapabilityTempo, models.CapabilityHarmony, models.CapabilityStructure, models.CapabilitySimilarTracks,
		},
		Reason: "the Cyanite GraphQL result schema is not verified: implement the async adapter (providers.Async) against the introspected schema of the account",
		Docs:   "https://api-docs.cyanite.ai/",
	}
}

// NewBridge is the connection point of Bridge.audio (no public reference).
func NewBridge(cfg PendingConfig) *Pending {
	return &Pending{
		ID: "bridge", On: cfg.Enabled,
		Caps:   []models.Capability{models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments},
		Reason: "Bridge.audio has no public api reference: available under contract only",
		Docs:   "https://www.bridge.audio/features/api/",
	}
}

// NewMusiMap is the connection point of MusiMap.
func NewMusiMap(cfg PendingConfig) *Pending {
	return &Pending{
		ID: "musimap", On: cfg.Enabled,
		Caps:   []models.Capability{models.CapabilityGenre, models.CapabilityMood},
		Reason: "the MusiMap tagging api (OAuth2, /v1/audio/tagging) is not verified against its OpenAPI document yet",
		Docs:   "https://developers.musimap.com/",
	}
}

// NewAIMS is the connection point of AIMS (similarity search).
func NewAIMS(cfg PendingConfig) *Pending {
	return &Pending{
		ID: "aims", On: cfg.Enabled,
		Caps:   []models.Capability{models.CapabilitySimilarTracks},
		Reason: "the AIMS api has no public documentation: available under contract only",
		Docs:   "https://www.aimsapi.com/",
	}
}

// NewMusicAtlas is the connection point of MusicAtlas.
func NewMusicAtlas(cfg PendingConfig) *Pending {
	return &Pending{
		ID: "musicatlas", On: cfg.Enabled,
		Caps:   []models.Capability{models.CapabilitySimilarArtists, models.CapabilitySimilarTracks, models.CapabilityGenre},
		Reason: "the MusicAtlas endpoints (similar_tracks, similar_artists, describe_track) are not verified yet",
		Docs:   "https://musicatlas.ai/developer/docs",
	}
}

// NewTrackTag is the connection point of TrackTag.
func NewTrackTag(cfg PendingConfig) *Pending {
	return &Pending{
		ID: "tracktag", On: cfg.Enabled,
		Caps:   []models.Capability{models.CapabilityGenre, models.CapabilityMood},
		Reason: "the TrackTag async api paths are not verified yet",
		Docs:   "https://tracktag.me/developers",
	}
}

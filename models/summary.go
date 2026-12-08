package models

// Summary is the human readable and semantic report made by OpenAI from
// every provider result (schemas/music_summary.json). It never holds
// measured values. Title, SimilarArtists, SimilarTracks and Lyrics are part
// of the model output only: the pipeline merges them into the report blocks
// and clears them, so they are not published (omitempty).
type Summary struct {
	Title              string        `json:"title,omitempty"`
	Description        Descriptions  `json:"description"`
	Genres             SummaryGenres `json:"genres"`
	Moods              []string      `json:"moods"`
	Emotions           []string      `json:"emotions"`
	Themes             []string      `json:"themes"`
	Instruments        []string      `json:"instruments"`
	Textures           []string      `json:"textures"`
	Influences         []string      `json:"influences"`
	Eras               []string      `json:"eras"`
	Vocals             Vocals        `json:"vocals"`
	Production         Production    `json:"production"`
	Activities         []string      `json:"activities"`
	Situations         []string      `json:"situations"`
	Seasons            []string      `json:"seasons"`
	TimeOfDay          []string      `json:"time_of_day"`
	AudienceHypotheses []string      `json:"audience_hypotheses"`
	PlaylistTags       []string      `json:"playlist_tags"`
	SearchTags         []string      `json:"search_tags"`
	Highlights         []string      `json:"highlights"`
	Strengths          []string      `json:"strengths"`
	Uncertainties      []string      `json:"uncertainties"`
	Contradictions     []string      `json:"contradictions"`
	SearchText         string        `json:"search_text"`

	// suggestions of the model: marked style_inference, never scored
	SimilarArtists []SummarySimilarArtist `json:"similar_artists,omitempty"`
	SimilarTracks  []SummarySimilarTrack  `json:"similar_tracks,omitempty"`

	// lyrics analysis, only when lyrics were supplied
	Lyrics *SummaryLyrics `json:"lyrics,omitempty"`

	Language string `json:"language"`
}

// Descriptions of different lengths and angles.
type Descriptions struct {
	Short      string `json:"short"`
	Medium     string `json:"medium"`
	Long       string `json:"long"`
	Editorial  string `json:"editorial"`
	Production string `json:"production"`
	Vibe       string `json:"vibe"`
}

// SummaryGenres are keys of the genre reference (prompts/refgenres.txt)
// such as pop.synth; free normalized tags when no reference is loaded.
type SummaryGenres struct {
	Primary   string   `json:"primary"`
	Secondary []string `json:"secondary"`
	Related   []string `json:"related"`

	// the numbers of the keys in the reference, set by the service
	IDs *GenreIDs `json:"ids,omitempty"`
}

// GenreIDs are the reference numbers of the genres, in their order.
type GenreIDs struct {
	Primary   int   `json:"primary"`
	Secondary []int `json:"secondary"`
	Related   []int `json:"related"`
}

// Vocals are acoustic descriptions of the voice: never an identity.
type Vocals struct {
	Present   *bool    `json:"present"`
	Type      string   `json:"type"` // acoustic register: low_pitched, high_pitched, ...
	Styles    []string `json:"styles"`
	Rap       *bool    `json:"rap"`
	Spoken    *bool    `json:"spoken"`
	Backing   *bool    `json:"backing"`
	Harmonies *bool    `json:"harmonies"`
	Languages []string `json:"languages"`
}

// Production characteristics.
type Production struct {
	Style       []string `json:"style"`
	Character   []string `json:"character"`
	Arrangement []string `json:"arrangement"`
	Effects     []string `json:"effects"`
	Recording   *string  `json:"recording"`
}

// SummarySimilarArtist is a stylistic suggestion of the model.
type SummarySimilarArtist struct {
	Name   string `json:"name"`
	Reason string `json:"reason"`
}

// SummarySimilarTrack is a stylistic suggestion of the model.
type SummarySimilarTrack struct {
	Artist string `json:"artist"`
	Title  string `json:"title"`
	Reason string `json:"reason"`
}

// SummaryLyrics is the analysis of supplied lyrics.
type SummaryLyrics struct {
	Summary     string   `json:"summary"`
	Topics      []string `json:"topics"`
	Keywords    []string `json:"keywords"`
	Sentiment   *string  `json:"sentiment"` // positive, negative, mixed, neutral
	Explicit    *bool    `json:"explicit"`
	Translation string   `json:"translation"`
}

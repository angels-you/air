package models

import (
	"encoding/json"
	"strings"
	"time"
)

// Part names one result message of a job. A job is answered in parts, each
// on its own subject (NATS_RESULT_<PART>) as soon as the providers it is
// made of have ended, and then by PartComplete: there is no other answer.
// Every part carries the track id of the job.
type Part string

// The parts of a report.
const (
	PartBase        Part = "base"        // the file: format, loudness, quality
	PartFingerprint Part = "fingerprint" // which recording it is: fingerprints, recognition, catalogs
	PartTone        Part = "tone"        // bpm, key, features, spectrum
	PartStruct      Part = "struct"      // sections of the track and its beat grid
	PartLyrics      Part = "lyrics"      // the vocals: the language, the words, the stems
	PartGenres      Part = "genres"      // genres of the reference
	PartMood        Part = "mood"        // moods, emotions, activities
	PartSum         Part = "sum"         // descriptions of the summary
	PartSimilar     Part = "similar"     // similar artists and tracks
	PartVectors     Part = "vectors"     // embeddings of the audio
	PartComplete    Part = "complete"    // the end of the job: status, cost, providers
)

// Parts are the data parts in the order of a full publication;
// PartComplete follows them.
var Parts = []Part{
	PartBase, PartFingerprint, PartTone, PartStruct, PartLyrics,
	PartGenres, PartMood, PartSum, PartSimilar, PartVectors,
}

// PartKeys are the keys of the data messages of a job, in order: the
// names of Parts. Result.Parts and the message ids use them.
var PartKeys = func() []string {
	out := make([]string, 0, len(Parts))
	for _, part := range Parts {
		out = append(out, string(part))
	}

	return out
}()

// PartOf is the part of a message key.
func PartOf(key string) Part {
	return Part(key)
}

// PartState is the state of one message in the report.
type PartState struct {
	Status    Status   `json:"status"`              // complete, partial, failed, skipped
	Providers []string `json:"providers,omitempty"` // the planned providers it is made of
}

// PartHead starts every part message.
type PartHead struct {
	SchemaVersion int    `json:"schema_version"`
	JobID         string `json:"job_id"`
	ID            any    `json:"id"` // the track id of the job: an integer or a string
	UID           int64  `json:"uid"`
	Part          Part   `json:"part"`

	// Status of the part:
	//
	//	complete  every provider of the part that ran answered
	//	partial   some of them failed: the data is what the others gave
	//	failed    none answered and one failed, or the job failed
	//	skipped   not asked for, or no provider of the part ran
	Status Status `json:"status"`

	ElapsedMS int64 `json:"elapsed_ms"` // from the start of the job to this part
	Updated   int64 `json:"updated"`    // unix seconds

	// Providers of the part and Provenance of its values, as in the report
	Providers  map[string]*ProviderState `json:"providers,omitempty"`
	Provenance map[string]Provenance     `json:"provenance,omitempty"`

	Errors []*ProviderError `json:"errors,omitempty"` // job level, of a failed job

	// Object is set instead of the data when the part is too big for a
	// NATS message: the whole part is in the NATS Object Store
	Object *ObjectRef `json:"object,omitempty"`
}

// Head is the head of a part message.
func (a *PartHead) Head() *PartHead { return a }

// ResultBase is the technical analysis of the file.
type ResultBase struct {
	PartHead
	Technical *Technical `json:"technical"`
}

// ResultFingerprint identifies the recording.
type ResultFingerprint struct {
	PartHead
	Fingerprints []Fingerprint  `json:"fingerprints"`
	Recognition  []*Recognition `json:"recognition"`
	Metadata     map[string]any `json:"metadata"` // catalog data: musicbrainz, ...
}

// UnmarshalJSON also reads fingerprint messages retained from schema 2.
func (a *ResultFingerprint) UnmarshalJSON(data []byte) error {
	type plain ResultFingerprint
	var v struct {
		plain
		Recognition Recognitions `json:"recognition"`
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}

	*a = ResultFingerprint(v.plain)
	a.Recognition = list(v.Recognition)
	a.ID = IDOf(data)
	return nil
}

// ResultTone is the measured music: tempo, key, features, spectrum. It
// comes from the fast analyzers (essentia, librosa, ...) and never waits
// for a structure model or a separation: Music has no beats, time
// signature or stems here.
type ResultTone struct {
	PartHead
	Music *Music `json:"music"`
}

// ResultStruct is the structure of the track and, when the structure
// analyzer measures one (allinone), its beat grid.
type ResultStruct struct {
	PartHead
	Structure     []Section `json:"structure"`
	TimeSignature *string   `json:"time_signature,omitempty"`
	Beats         []float64 `json:"beats,omitempty"`     // seconds
	Downbeats     []float64 `json:"downbeats,omitempty"` // seconds
}

// ResultLyrics is the vocals: the language and, when transcribed, the
// words, and what the separation says about the voice. The analysis of
// the words by the summary (topics, sentiment, ...) is in ResultSum.Lyrics:
// this part never waits for it.
type ResultLyrics struct {
	PartHead
	Lyrics *Lyrics        `json:"lyrics"`
	Stems  map[string]any `json:"stems,omitempty"` // relative energies and the presence of the voice (demucs)
}

// ResultGenres are the genres of the summary.
type ResultGenres struct {
	PartHead
	Genres *SummaryGenres `json:"genres"`
}

// ResultMood is the mood of the summary.
type ResultMood struct {
	PartHead
	Mood *SummaryMood `json:"mood"`
}

// SummaryMood are the mood fields of Summary.
type SummaryMood struct {
	Moods      []string `json:"moods"`
	Emotions   []string `json:"emotions"`
	Themes     []string `json:"themes"`
	Activities []string `json:"activities"`
	Situations []string `json:"situations"`
	Seasons    []string `json:"seasons"`
	TimeOfDay  []string `json:"time_of_day"`
}

// ResultSum is the text of the summary: everything of Summary that is not
// in ResultGenres or ResultMood.
type ResultSum struct {
	PartHead
	Summary *SummaryText   `json:"summary"`
	Lyrics  *SummaryLyrics `json:"lyrics"` // the analysis of the words, when there are words
	Report  *ReportInfo    `json:"report"` // the prompt, schema and model
}

// SummaryText are the descriptive fields of Summary.
type SummaryText struct {
	Description        Descriptions `json:"description"`
	Instruments        []string     `json:"instruments"`
	Textures           []string     `json:"textures"`
	Influences         []string     `json:"influences"`
	Eras               []string     `json:"eras"`
	Vocals             Vocals       `json:"vocals"`
	Production         Production   `json:"production"`
	AudienceHypotheses []string     `json:"audience_hypotheses"`
	PlaylistTags       []string     `json:"playlist_tags"`
	SearchTags         []string     `json:"search_tags"`
	Highlights         []string     `json:"highlights"`
	Strengths          []string     `json:"strengths"`
	Uncertainties      []string     `json:"uncertainties"`
	Contradictions     []string     `json:"contradictions"`
	SearchText         string       `json:"search_text"`
	Language           string       `json:"language"`
}

// ResultSimilar are the similar artists and tracks.
type ResultSimilar struct {
	PartHead
	Artists []SimilarArtist `json:"artists"`
	Tracks  []SimilarTrack  `json:"tracks"`
}

// ResultVectors are the embeddings of the audio; every embedding names its
// own vector space. Text embeddings are not published.
type ResultVectors struct {
	PartHead
	Embeddings []Embedding `json:"embeddings"`
}

// ResultComplete ends a job: nothing follows it, and there is no other
// final message. Its status is the status of the job; the data is in the
// parts before it.
type ResultComplete struct {
	PartHead
	Profile  string `json:"profile"`
	Created  int64  `json:"created"`  // unix seconds of the job
	Started  int64  `json:"started"`  // unix seconds
	Finished int64  `json:"finished"` // unix seconds

	Parts map[string]*PartState `json:"parts"` // every data part of the job by name

	Cost     CostReport `json:"cost"`
	Usage    Usage      `json:"usage"`
	Warnings []string   `json:"warnings"`

	Meta json.RawMessage `json:"meta,omitempty"`
}

// Message is one part ready to be published.
type Message struct {
	Part Part
	Key  string // the name of the part
	Body any    // *ResultBase, *ResultTone, ...

	// Large: the body goes through the object store whatever its size
	Large bool
}

// Head of the body.
func (a *Message) Head() *PartHead {
	h, ok := a.Body.(interface{ Head() *PartHead })
	if !ok {
		return nil
	}

	return h.Head()
}

// Stub is the head alone with the reference of the stored body.
func (a *Message) Stub(ref *ObjectRef) *PartHead {
	h := *a.Head()
	h.Providers, h.Provenance, h.Object = nil, nil, ref

	return &h
}

// provenance prefixes of the parts: the paths of the report a part holds.
var partProvenance = map[string][]string{
	string(PartBase):        {"technical"},
	string(PartFingerprint): {"recognition", "metadata"},
	string(PartTone):        {"music"},
	string(PartStruct):      {"structure", "music.beats", "music.downbeats", "music.time_signature"},
	string(PartLyrics):      {"lyrics.text", "lyrics.language", "music.stems"},
	string(PartSum):         {"lyrics.summary"},
}

// held reports a provenance path of the part key. The grid and the stems
// are measured into the music block of the report, but belong to the
// struct and lyrics parts.
func held(key, path string) bool {
	in := func(part string) bool {
		for _, prefix := range partProvenance[part] {
			if path == prefix || strings.HasPrefix(path, prefix+".") {
				return true
			}
		}

		return false
	}

	if key == string(PartTone) && (in(string(PartStruct)) || in(string(PartLyrics))) {
		return false
	}

	return in(key)
}

// head of the message key from the report.
func (a *Result) head(key string) PartHead {
	h := PartHead{
		SchemaVersion: a.SchemaVersion, JobID: a.JobID, ID: a.ID, UID: a.UID,
		Part: PartOf(key), Status: StatusFailed,
		ElapsedMS: a.ElapsedMS, Updated: time.Now().Unix(),
	}

	st := a.Parts[key]
	if st == nil {
		// the job ended before its parts were known: its errors say why.
		// A report stored by a version without parts has the job status
		h.Errors = a.Errors
		if a.Status != StatusFailed && len(a.Parts) == 0 {
			h.Status = a.Status
		}

		return h
	}

	h.Status = st.Status
	if a.Status == StatusFailed && st.Status != StatusSkipped {
		h.Errors = a.Errors
	}

	for _, name := range st.Providers {
		if p := a.Providers[name]; p != nil {
			if h.Providers == nil {
				h.Providers = map[string]*ProviderState{}
			}
			h.Providers[name] = p
		}
	}

	for path, v := range a.Provenance {
		if held(key, path) {
			if h.Provenance == nil {
				h.Provenance = map[string]Provenance{}
			}
			h.Provenance[path] = v
		}
	}

	return h
}

// Message is one part of the report by its key: the same data as the
// block of the report, nothing more. It is nil for an unknown key.
func (a *Result) Message(key string) *Message {
	h := a.head(key)
	m := &Message{Part: h.Part, Key: key}

	switch key {
	case string(PartBase):
		m.Body = &ResultBase{PartHead: h, Technical: a.Technical}

	case string(PartFingerprint):
		m.Body = &ResultFingerprint{PartHead: h, Fingerprints: list(a.Fingerprints), Recognition: list(a.Recognition), Metadata: a.Metadata}

	case string(PartTone):
		m.Body = &ResultTone{PartHead: h, Music: a.Music.Tone()}

	case string(PartStruct):
		v := &ResultStruct{PartHead: h, Structure: list(a.Structure)}
		if a.Music != nil {
			v.TimeSignature, v.Beats, v.Downbeats = a.Music.TimeSignature, a.Music.Beats, a.Music.Downbeats
		}
		m.Body = v

	case string(PartLyrics):
		v := &ResultLyrics{PartHead: h, Lyrics: a.Lyrics.Transcript()}
		if a.Music != nil {
			v.Stems = a.Music.Stems
		}
		m.Body = v

	case string(PartGenres):
		v := &ResultGenres{PartHead: h}
		if a.Summary != nil {
			g := a.Summary.Genres
			v.Genres = &g
		}
		m.Body = v

	case string(PartMood):
		m.Body = &ResultMood{PartHead: h, Mood: a.Summary.Mood()}

	case string(PartSum):
		v := &ResultSum{PartHead: h, Summary: a.Summary.Text(), Report: a.Report}
		if a.Summary != nil {
			v.Lyrics = a.Lyrics.Analysis()
		}
		m.Body = v

	case string(PartSimilar):
		m.Body = &ResultSimilar{PartHead: h, Artists: list(a.SimilarArtists), Tracks: list(a.SimilarTracks)}

	case string(PartVectors):
		v := &ResultVectors{PartHead: h, Embeddings: []Embedding{}}
		for _, e := range a.Embeddings {
			if e.Audio() {
				v.Embeddings = append(v.Embeddings, e)
			}
		}
		m.Body, m.Large = v, a.Large && len(v.Embeddings) > 0

	default:
		return nil
	}

	return m
}

// Messages are every data part of the report, in order.
func (a *Result) Messages() []*Message {
	out := make([]*Message, 0, len(PartKeys))
	for _, key := range PartKeys {
		out = append(out, a.Message(key))
	}

	return out
}

// Complete is the message that ends the job.
func (a *Result) Complete() *Message {
	h := a.head(string(PartComplete))
	h.Status, h.Errors, h.Providers, h.Provenance = a.Status, a.Errors, a.Providers, nil

	parts := map[string]*PartState{}
	for _, key := range PartKeys {
		st := a.Parts[key]
		if st == nil {
			st = &PartState{Status: StatusFailed}
		}
		parts[key] = st
	}

	return &Message{Part: PartComplete, Key: string(PartComplete), Body: &ResultComplete{
		PartHead: h,
		Profile:  a.Profile, Created: a.Created, Started: a.Started, Finished: a.Finished,
		Parts: parts, Cost: a.Cost, Usage: a.Usage,
		Warnings: list(a.Warnings), Meta: a.Meta,
	}}
}

// list is never null in JSON.
func list[T any](v []T) []T {
	if v == nil {
		return []T{}
	}

	return v
}

// Mood are the mood fields of the summary; nil without a summary.
func (a *Summary) Mood() *SummaryMood {
	if a == nil {
		return nil
	}

	return &SummaryMood{
		Moods: a.Moods, Emotions: a.Emotions, Themes: a.Themes, Activities: a.Activities,
		Situations: a.Situations, Seasons: a.Seasons, TimeOfDay: a.TimeOfDay,
	}
}

// Text are the descriptive fields of the summary; nil without a summary.
func (a *Summary) Text() *SummaryText {
	if a == nil {
		return nil
	}

	return &SummaryText{
		Description: a.Description, Instruments: a.Instruments, Textures: a.Textures,
		Influences: a.Influences, Eras: a.Eras, Vocals: a.Vocals, Production: a.Production,
		AudienceHypotheses: a.AudienceHypotheses, PlaylistTags: a.PlaylistTags, SearchTags: a.SearchTags,
		Highlights: a.Highlights, Strengths: a.Strengths, Uncertainties: a.Uncertainties,
		Contradictions: a.Contradictions, SearchText: a.SearchText, Language: a.Language,
	}
}

// Tone is the music block without what the structure analyzer and the
// separation measure into it: the beat grid and the stems. It is nil
// without a music block.
func (a *Music) Tone() *Music {
	if a == nil {
		return nil
	}

	c := *a
	c.TimeSignature, c.Beats, c.Downbeats, c.Stems = nil, nil, nil, nil

	return &c
}

// Transcript is the lyrics without the analysis of the summary: what the
// transcription alone gave. It is nil without lyrics.
func (a *Lyrics) Transcript() *Lyrics {
	if a == nil {
		return nil
	}

	c := *a
	c.Translation, c.Summary, c.Sentiment, c.Explicit = "", "", nil, nil
	c.Topics, c.Keywords = []string{}, []string{}

	return &c
}

// Analysis is what the summary said about the words; nil when it said
// nothing.
func (a *Lyrics) Analysis() *SummaryLyrics {
	if a == nil {
		return nil
	}

	if a.Summary == "" && a.Translation == "" && len(a.Topics) == 0 && len(a.Keywords) == 0 && a.Sentiment == nil && a.Explicit == nil {
		return nil
	}

	return &SummaryLyrics{
		Summary: a.Summary, Topics: list(a.Topics), Keywords: list(a.Keywords),
		Sentiment: a.Sentiment, Explicit: a.Explicit, Translation: a.Translation,
	}
}

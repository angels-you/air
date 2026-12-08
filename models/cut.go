package models

// InputCondensed marks what a model heard when it was not the track as
// it is: the condensed version, the track without its repeats.
const InputCondensed = "condensed"

// CutList is the answer of the condense provider: the parts of the track
// that, joined, are a shorter version where repeated material (a second
// chorus) sounds once. It also carries who reads that version, so a
// provider needs nothing but this result to decide what it listens to.
type CutList struct {
	Duration float64      `json:"duration"` // seconds of the track
	Seconds  float64      `json:"seconds"`  // seconds of the kept parts together
	Ratio    float64      `json:"ratio"`    // Seconds / Duration
	Segments []CutSegment `json:"segments"` // in the order of time, never overlapping

	// the configuration of the condense provider
	Providers  []string `json:"providers,omitempty"`   // who reads the condensed version
	MaxSeconds float64  `json:"max_seconds,omitempty"` // the longest condensed version, 0: no limit
}

// CutSegment is one kept part of the track, in seconds of the track.
type CutSegment struct {
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Group   int     `json:"group"`   // the group of repeats it stands for
	Rank    int     `json:"rank"`    // 1 is kept first under a duration limit
	Repeats int     `json:"repeats"` // how many times the group sounds, 1: unique
	Covers  float64 `json:"covers"`  // seconds of the track it stands for, its own included
}

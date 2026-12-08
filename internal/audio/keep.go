package audio

import (
	"crypto/sha256"
	"encoding/hex"
	"sort"
	"strconv"
	"strings"

	"github.com/angels-you/air/models"
)

// A condensed version of a track is the track without its repeats: the
// parts of a cut list (Spec.Keep) joined in one file. Times inside such a
// file are not times of the track: File.Source and File.Parts map them
// back, and File.Analyzed names the parts the file is made of.

const (
	// KeepFade is the fade in and out of every joined part, in seconds:
	// long enough to hide the click of a cut, too short to be heard.
	KeepFade = 0.015

	// KeepMinPiece is the shortest part of a segment worth keeping when a
	// duration limit cuts it (Keep), in seconds.
	KeepMinPiece = 5.0

	// LabelCondensed is the label of the analyzed parts of a condensed file.
	LabelCondensed = "condensed"
)

// Range is a part of a track in seconds.
type Range struct {
	Start float64
	End   float64
}

// Merge is list in the order of time, in milliseconds, without empty
// parts: the parts that touch or overlap are joined, and with a
// duration above 0 everything is cut to the track.
func Merge(list []Range, duration float64) []Range {
	sorted := make([]Range, 0, len(list))
	for _, r := range list {
		r.Start = round3(max(r.Start, 0))
		r.End = round3(r.End)
		if duration > 0 {
			r.End = min(r.End, round3(duration))
		}

		if r.End > r.Start {
			sorted = append(sorted, r)
		}
	}

	sort.SliceStable(sorted, func(i, j int) bool { return sorted[i].Start < sorted[j].Start })

	var out []Range
	for _, r := range sorted {
		if n := len(out); n > 0 && r.Start <= out[n-1].End {
			out[n-1].End = max(out[n-1].End, r.End)
			continue
		}

		out = append(out, r)
	}

	return out
}

// Total is the length of every part together, in seconds.
func Total(list []Range) float64 {
	sum := 0.0
	for _, r := range list {
		sum += r.End - r.Start
	}

	return round3(sum)
}

// Keep turns the segments of a cut list into the parts to keep within
// budget seconds. Without a budget (0) it is every segment. With one the
// segments are taken by their rank, 1 first, until the budget is full:
// the first that does not fit is cut to what is left when that is at
// least KeepMinPiece, else left out, and nothing after it is taken. The
// parts come back in the order of time, merged.
func Keep(segments []models.CutSegment, budget float64) []Range {
	ranked := append([]models.CutSegment(nil), segments...)
	sort.SliceStable(ranked, func(i, j int) bool { return ranked[i].Rank < ranked[j].Rank })

	var out []Range
	left := budget
	for _, s := range ranked {
		length := s.End - s.Start
		if length <= 0 {
			continue
		}

		if budget <= 0 || length <= left {
			out = append(out, Range{Start: s.Start, End: s.End})
			left -= length
			continue
		}

		// a budget shorter than the best segment still keeps its start
		if left >= KeepMinPiece || len(out) == 0 {
			out = append(out, Range{Start: s.Start, End: s.Start + left})
		}

		break
	}

	return Merge(out, 0)
}

// keepName is the part of a file name that tells one keep list from
// another: its length and 8 hex digits of its parts.
func keepName(list []Range) string {
	var b strings.Builder
	for _, r := range list {
		b.WriteString(num3(r.Start) + "-" + num3(r.End) + ";")
	}

	sum := sha256.Sum256([]byte(b.String()))

	return LabelCondensed + "_" + num(Total(list)) + "s_" + hex.EncodeToString(sum[:4])
}

// keepFilter is the ffmpeg filter graph that joins the parts of the
// first audio stream: every part is cut, starts at 0 and fades in and
// out, then all are concatenated. A part at the very start of the track
// keeps its attack and one at the very end (duration, 0: unknown) its
// tail. Only numbers formatted here go into the graph.
func keepFilter(list []Range, duration float64) string {
	n := len(list)

	var b strings.Builder
	if n > 1 {
		b.WriteString("[0:a:0]asplit=" + strconv.Itoa(n))
		for i := range list {
			b.WriteString("[s" + strconv.Itoa(i) + "]")
		}
		b.WriteString(";")
	}

	for i, r := range list {
		in, out := "[0:a:0]", "[out]"
		if n > 1 {
			in, out = "[s"+strconv.Itoa(i)+"]", "[p"+strconv.Itoa(i)+"]"
		}

		length := r.End - r.Start
		fade := min(KeepFade, length/2)

		b.WriteString(in + "atrim=start=" + num3(r.Start) + ":end=" + num3(r.End) + ",asetpts=PTS-STARTPTS")
		if r.Start > 0 {
			b.WriteString(",afade=t=in:st=0:d=" + num3(fade))
		}
		if duration <= 0 || r.End < round3(duration) {
			b.WriteString(",afade=t=out:st=" + num3(length-fade) + ":d=" + num3(fade))
		}
		b.WriteString(out)

		if n > 1 {
			b.WriteString(";")
		}
	}

	if n > 1 {
		for i := range list {
			b.WriteString("[p" + strconv.Itoa(i) + "]")
		}
		b.WriteString("concat=n=" + strconv.Itoa(n) + ":v=0:a=1[out]")
	}

	return b.String()
}

// Condensed reports a file joined from parts of its source.
func (a *File) Condensed() bool {
	return a != nil && len(a.Keep) > 0
}

// Source is the time in the source of the time t of the file: through
// the kept parts for a condensed file, shifted by the start of the
// window for the others. A time at a cut is the start of the part after
// it; a time after the end is the end of the last part.
func (a *File) Source(t float64) float64 {
	if !a.Condensed() {
		return round3(a.Spec.Start + t)
	}

	at := 0.0
	for _, r := range a.Keep {
		length := r.End - r.Start
		if t < at+length {
			return round3(r.Start + max(t-at, 0))
		}

		at += length
	}

	return a.Keep[len(a.Keep)-1].End
}

// Parts are the parts of the source that sound between start and end of
// the file: one for a file that is not condensed or when both lie in one
// kept part, one per kept part when a cut is between them.
func (a *File) Parts(start, end float64) []Range {
	if end <= start {
		return nil
	}

	if !a.Condensed() {
		return []Range{{Start: round3(a.Spec.Start + start), End: round3(a.Spec.Start + end)}}
	}

	var out []Range
	at := 0.0
	for _, r := range a.Keep {
		length := r.End - r.Start
		from, to := max(start, at), min(end, at+length)

		// a millisecond of a neighbour is the rounding, not a part
		if to-from > 0.001 {
			out = append(out, Range{Start: round3(r.Start + from - at), End: round3(r.Start + to - at)})
		}

		at += length
	}

	return out
}

// Span is the one part of the source between start and end of the file;
// false when a cut lies between them: no single part of the track is it.
func (a *File) Span(start, end float64) (Range, bool) {
	parts := a.Parts(start, end)
	if len(parts) != 1 {
		return Range{}, false
	}

	return parts[0], true
}

// Analyzed are the parts of the track the file holds: the kept parts
// with the label condensed, else its one window with label.
func (a *File) Analyzed(label string) []models.AnalyzedSegment {
	if !a.Condensed() {
		return []models.AnalyzedSegment{{Start: a.Spec.Start, End: a.Spec.Start + a.Duration, Label: label}}
	}

	out := make([]models.AnalyzedSegment, 0, len(a.Keep))
	for _, r := range a.Keep {
		out = append(out, models.AnalyzedSegment{Start: r.Start, End: r.End, Label: LabelCondensed})
	}

	return out
}

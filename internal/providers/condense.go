package providers

import (
	"context"
	"slices"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/models"
)

// Condense is the provider that finds the repeats of a track and answers
// the cut list of a shorter version (models.CutList). A provider that
// only needs to know what the track sounds like names it in Info.After
// and reads that version through Condensed: about half of the audio.
const Condense = "condense"

// CondenseMaxRatio is the share of the track from which a cut is not
// worth a second file: a cut list that keeps 90% or more of the track
// saves nothing, so every reader gets what it read without it.
const CondenseMaxRatio = 0.9

// CutFor is the cut list of the job when the provider name reads the
// condensed version: the condense provider gave one, it removes enough
// (CondenseMaxRatio) and name is in its list of readers. nil in every
// other case: no condense provider, a failed, skipped or unavailable
// one, a cut that keeps nearly everything, a provider outside the list.
func CutFor(req *Request, name string) *models.CutList {
	if req == nil || req.Results == nil {
		return nil
	}

	r := req.Results.Useful(Condense)
	if r == nil || r.Out == nil || r.Out.Cut == nil {
		return nil
	}

	c := r.Out.Cut
	if len(c.Segments) == 0 || c.Ratio <= 0 || c.Ratio >= CondenseMaxRatio || !slices.Contains(c.Providers, name) {
		return nil
	}

	return c
}

// Condensed is the condensed version of spec for the provider name: the
// parts of the cut list within limit seconds (0: no limit of the caller)
// and the limit of the configuration, joined from the original or from
// spec.Source. nil when name does not read the condensed version
// (CutFor) or the file cannot be made: the caller then reads what it
// read before, so a missing or broken cut never fails a provider.
func Condensed(ctx context.Context, req *Request, name string, spec audio.Spec, limit float64) *audio.File {
	c := CutFor(req, name)
	if c == nil || req.Prep == nil {
		return nil
	}

	if c.MaxSeconds > 0 && (limit <= 0 || c.MaxSeconds < limit) {
		limit = c.MaxSeconds
	}

	spec.Start, spec.Duration = 0, 0
	spec.Keep = audio.Keep(c.Segments, limit)
	if len(spec.Keep) == 0 {
		return nil
	}

	f, err := req.Prep.Get(ctx, spec)
	if err != nil || !f.Condensed() {
		if err != nil && req.Log != nil {
			req.Log.Warn("condensed audio not made: the provider reads the original", "provider", name, "error", err.Error())
		}

		return nil
	}

	return f
}

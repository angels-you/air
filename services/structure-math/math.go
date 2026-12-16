// Package structuremath finds changes in a uniformly sampled amplitude
// envelope. It never opens an audio file.
package structuremath

import (
	"context"
	"errors"
	"math"
	"slices"
	"time"

	"pgregory.net/changepoint"

	"github.com/angels-you/air/models"
	"github.com/angels-you/air/services/structure"
)

// Config sets time scales, independent of the resolution of the waveform.
type Config struct {
	MinDuration    time.Duration `env:"MIN_DURATION"`
	MaxDuration    time.Duration `env:"MAX_DURATION"`
	SmoothWindow   time.Duration `env:"SMOOTH_WINDOW"`
	FeatureStep    time.Duration `env:"FEATURE_STEP"`
	BoundaryWindow time.Duration `env:"BOUNDARY_WINDOW"`
	SplitWindow    time.Duration `env:"SPLIT_WINDOW"`
}

// Defaults returns the AIR section settings.
func Defaults() Config {
	return Config{
		MinDuration: 15 * time.Second, MaxDuration: 590 * time.Second,
		SmoothWindow: 2 * time.Second, FeatureStep: 500 * time.Millisecond,
		BoundaryWindow: 3 * time.Second, SplitWindow: 30 * time.Second,
	}
}

// Validate rejects durations that cannot define a usable segmentation.
func (a Config) Validate() error {
	switch {
	case a.MinDuration <= 0 || a.MaxDuration < a.MinDuration:
		return errors.New("STRUCTURE_MATH_MIN_DURATION must be positive and at most STRUCTURE_MATH_MAX_DURATION")
	case a.FeatureStep <= 0 || a.SmoothWindow <= 0:
		return errors.New("STRUCTURE_MATH_FEATURE_STEP and STRUCTURE_MATH_SMOOTH_WINDOW must be positive")
	case a.BoundaryWindow < 0 || a.SplitWindow < 0:
		return errors.New("STRUCTURE_MATH_BOUNDARY_WINDOW and STRUCTURE_MATH_SPLIT_WINDOW must be nonnegative")
	}
	return nil
}

type track struct {
	Config
	step   float64
	level  []float64
	result structure.Result
}

// Analyze returns sections in seconds for linear amplitudes (1 = full scale).
// The caller owns the waveform. Only the measured levels, never label scores,
// enter the change detector.
func (a Config) Analyze(ctx context.Context, duration float64, waveform []float64) (*structure.Result, error) {
	started := time.Now()
	if err := a.Validate(); err != nil {
		return nil, err
	}
	if !(duration > 0) || math.IsInf(duration, 0) || len(waveform) == 0 || duration/float64(len(waveform)) == 0 {
		return nil, errors.New("positive finite duration and nonempty waveform required")
	}
	if duration/a.MaxDuration.Seconds() >= float64(math.MaxInt) {
		return nil, errors.New("section count overflows int")
	}
	for _, v := range waveform {
		if !(v >= 0 && v <= 1) {
			return nil, errors.New("waveform amplitudes must be finite and within 0..1")
		}
	}

	t := track{
		Config: a,
		step:   duration / float64(len(waveform)),
		result: structure.Result{Provider: models.StructureMath, Duration: duration, Model: "ed-pelt", Device: "cpu"},
	}
	t.smooth(waveform)

	// Preserve sustained silence before smoothing can smear its edges.
	// -120 dBFS is below even the lowest nonzero Bee peak.
	const silence = 1e-6
	start := 0
	for i := 0; i < len(waveform); {
		if waveform[i] > silence {
			i++
			continue
		}
		j := i + 1
		for j < len(waveform) && waveform[j] <= silence {
			j++
		}
		if float64(j-i)*t.step >= 0.5 || j-i == len(waveform) {
			if err := t.music(ctx, start, i); err != nil {
				return nil, err
			}
			t.emit(i, j, structure.Silence)
			start = j
		}
		i = j
	}
	if err := t.music(ctx, start, len(waveform)); err != nil {
		return nil, err
	}
	t.result.ProcessingMS = time.Since(started).Milliseconds()
	return &t.result, nil
}

// smooth computes a centered moving average in one pass.
func (a *track) smooth(raw []float64) {
	n := len(raw)
	radius := int(min(float64(n), math.Floor(a.SmoothWindow.Seconds()/a.step/2)))
	a.level = make([]float64, n)
	var sum float64
	left, right := 0, 0
	for i := range raw {
		for right < min(i+radius+1, n) {
			sum += raw[right]
			right++
		}
		for left < i-radius {
			sum -= raw[left]
			left++
		}
		a.level[i] = sum / float64(right-left)
	}
}

// music detects transitions between pauses. Each bin spans an integer
// range of source samples and the same mapping recovers the cut positions.
func (a *track) music(ctx context.Context, start, end int) error {
	if err := ctx.Err(); err != nil || start == end {
		return err
	}
	n := end - start
	bins := int(min(float64(n), math.Ceil(float64(n)*a.step/a.FeatureStep.Seconds())))
	if float64(n)*a.step < 2*a.MinDuration.Seconds() || bins <= 2 {
		a.emit(start, end, structure.Unknown)
		return nil
	}
	data := make([]float64, bins)
	for i := range data {
		lo, hi := start+i*n/bins, start+(i+1)*n/bins
		data[i] = a.mean(lo, hi)
	}
	minBins := max(1, int(math.Ceil(a.MinDuration.Seconds()*float64(bins)/(float64(n)*a.step))))
	cuts, err := a.detect(ctx, data, minBins, start, n)
	if err != nil {
		return err
	}
	a.refine(cuts)
	cuts = a.merge(cuts)
	for i, cut := range cuts[1:] {
		a.emit(cuts[i], cut, structure.Unknown)
	}
	return nil
}

// detect maps ED-PELT changes from bins to source samples.
func (a *track) detect(ctx context.Context, data []float64, minBins, start, n int) ([]int, error) {
	bins := len(data)
	cuts := []int{start}
	// Bound the cost of poorly pruned PELT searches on long steady signals.
	// Adjacent windows overlap, with each cut owned by one window only.
	width := max(512, 4*minBins)
	for pos := 0; pos < bins; pos += width {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		lo, hi := max(0, pos-width/4), min(bins, pos+width+width/4)
		if slices.Max(data[lo:hi])-slices.Min(data[lo:hi]) < 1e-12 {
			continue
		}
		for _, k := range changepoint.NonParametric(data[lo:hi], minBins) {
			k += lo
			if k >= pos && k < pos+width {
				cuts = append(cuts, start+k*n/bins)
			}
		}
	}
	return append(cuts, start+n), nil
}

// refine moves cuts to nearby troughs without crossing a neighbour.
func (a *track) refine(cuts []int) {
	for i := 1; i < len(cuts)-1; i++ {
		center := cuts[i]
		lo := (cuts[i-1]+center)/2 + 1
		hi := (center + cuts[i+1] - 1) / 2
		if k := a.valley(float64(center)*a.step, a.BoundaryWindow.Seconds(), lo, hi); k >= 0 {
			cuts[i] = k
		}
	}
}

// merge joins each short interval to the neighbour with closer amplitude.
// Compare at most one minimum duration on either side of the interval.
func (a *track) merge(cuts []int) []int {
	minimum := max(1, int(math.Ceil(a.MinDuration.Seconds()/a.step)))
	kept := cuts[:1]
	for i := 1; i < len(cuts); i++ {
		next := cuts[i]
		last := len(kept) - 1
		from := kept[last]
		if next-from < minimum {
			switch {
			case last == 0 && i < len(cuts)-1:
				continue
			case last > 0 && i == len(cuts)-1:
				kept = kept[:last]
			case last > 0:
				m := a.mean(from, next)
				left := a.mean(max(kept[last-1], from-minimum), from)
				right := a.mean(next, min(cuts[i+1], next+minimum))
				if math.Abs(m-left) > math.Abs(m-right) {
					continue
				}
				kept = kept[:last]
			}
		}
		kept = append(kept, next)
	}
	return kept
}

// mean returns the smoothed amplitude of a nonempty interval.
func (a *track) mean(lo, hi int) float64 {
	var sum float64
	for _, v := range a.level[lo:hi] {
		sum += v
	}
	return sum / float64(hi-lo)
}

// valley finds the lowest local trough in the allowed range, preferring
// the nearer one on ties. A flat signal leaves the proposed cut intact.
func (a *track) valley(center, window float64, lo, hi int) int {
	lo = max(lo, 1, int(math.Ceil(max(0, center-window)/a.step)))
	hi = min(hi, len(a.level)-2, int(math.Floor(min(a.result.Duration, center+window)/a.step)))
	best := -1
	for i := lo; i <= hi; i++ {
		l, v, r := a.level[i-1], a.level[i], a.level[i+1]
		if v > l || v > r || (v == l && v == r) {
			continue
		}
		if best < 0 || v < a.level[best] || (v == a.level[best] && math.Abs(float64(i)*a.step-center) < math.Abs(float64(best)*a.step-center)) {
			best = i
		}
	}
	return best
}

// emit enforces the hard limit after all refinement and merging. Reserve
// enough space for every remaining piece, even after shifting a cut.
func (a *track) emit(lo, hi int, label string) {
	start, end := float64(lo)*a.step, float64(hi)*a.step
	if hi == len(a.level) {
		end = a.result.Duration
	}
	limit := a.MaxDuration.Seconds()
	for left := int(math.Ceil((end - start) / limit)); left > 1; left-- {
		target := start + (end-start)/float64(left)
		low, high := end-float64(left-1)*limit, start+limit
		window := min(a.SplitWindow.Seconds(), (target-start)/2)
		if k := a.valley(target, window, max(lo+1, int(math.Ceil(low/a.step))), min(hi-1, int(math.Floor(high/a.step)))); k >= 0 {
			target = float64(k) * a.step
		}
		a.result.Segments = append(a.result.Segments, structure.Segment{Start: start, End: target, Label: label})
		start = target
	}
	a.result.Segments = append(a.result.Segments, structure.Segment{Start: start, End: end, Label: label})
}

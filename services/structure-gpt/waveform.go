// Package structuregpt prepares waveform images and validates inferred sections.
package structuregpt

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/png"
	"math"

	"github.com/angels-you/air/services/structure"
)

// Waveform renders RMS levels over equal time bins with a ten-division grid.
func Waveform(wave []float64) ([]byte, error) {
	if len(wave) == 0 {
		return nil, errors.New("no waveform")
	}
	const width, height = 1600, 400
	var levels [width]float64
	var peak float64
	for x := range levels {
		start := x * len(wave) / width
		end := max(start+1, (x+1)*len(wave)/width)
		var sum float64
		for _, v := range wave[start:end] {
			sum += v * v
		}
		levels[x] = math.Sqrt(sum / float64(end-start))
		peak = max(peak, levels[x])
	}

	img := image.NewGray(image.Rect(0, 0, width, height))
	for x, v := range levels {
		half := 0
		if peak > 0 {
			half = int(math.Round(v / peak * (height/2 - 8)))
		}
		for y := range height {
			shade := uint8(255)
			if y >= height/2-half && y < height/2+half {
				shade = 24
			}
			if x%(width/10) < 2 || y == height/2 {
				shade = 145
			}
			img.SetGray(x, y, color.Gray{Y: shade})
		}
	}
	var buf bytes.Buffer
	err := png.Encode(&buf, img)
	return buf.Bytes(), err
}

// Validate checks the schema-validated segments against the actual track.
// Snap only sub-millisecond rounding at the end of the recording.
func Validate(r *structure.Result, duration float64) error {
	const tolerance = 0.001
	if duration <= 0 || math.Abs(r.Duration-duration) > tolerance || len(r.Segments) == 0 {
		return errors.New("missing sections or incorrect duration")
	}
	if len(r.Segments) == 1 && r.Segments[0].Label == structure.Unknown {
		return errors.New("no identifiable sections")
	}
	var end float64
	for _, s := range r.Segments {
		if s.Start != end || s.End <= s.Start || s.Start >= duration || s.End > duration+tolerance {
			return errors.New("invalid section boundaries")
		}
		end = s.End
	}
	if math.Abs(end-duration) > tolerance {
		return errors.New("sections do not cover the entire track")
	}
	r.Duration = duration
	r.Segments[len(r.Segments)-1].End = duration
	return nil
}

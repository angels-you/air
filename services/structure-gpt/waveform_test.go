package structuregpt

import (
	"bytes"
	"image/png"
	"testing"

	"github.com/angels-you/air/services/structure"
)

// TestWaveform checks RMS binning and the time axis on a synthetic signal.
func TestWaveform(t *testing.T) {
	if _, err := Waveform(nil); err == nil {
		t.Fatal("accepted empty waveform")
	}
	wave := make([]float64, 3200)
	wave[21], wave[40], wave[41] = 1, 1, 1
	data, err := Waveform(wave)
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if img.Bounds().Dx() != 1600 || img.Bounds().Dy() != 400 {
		t.Fatal(img.Bounds())
	}
	for x, want := range map[int]int{10: 271, 20: 383, 30: 0} {
		dark := 0
		for y := range 400 {
			v, _, _, _ := img.At(x, y).RGBA()
			if v < 100<<8 {
				dark++
			}
		}
		if dark != want {
			t.Fatalf("column %d has %d dark pixels, want %d", x, dark, want)
		}
	}
}

// TestValidate checks edge rounding, coverage and unusable predictions.
func TestValidate(t *testing.T) {
	for _, s := range []structure.Segment{
		{Start: -1, End: 10}, {Start: 0, End: 9}, {End: 11}, {End: 10, Label: structure.Unknown}, {Start: 2, End: 1},
	} {
		r := &structure.Result{Duration: 10, Segments: []structure.Segment{s}}
		if Validate(r, 10) == nil {
			t.Fatal(s)
		}
	}
	r := &structure.Result{Duration: 10, Segments: []structure.Segment{{End: 4, Label: structure.Intro}, {Start: 4, End: 10, Label: structure.Verse}}}
	if err := Validate(r, 10.0004); err != nil || r.Segments[1].End != 10.0004 {
		t.Fatal(err, r)
	}
	r.Segments[1].Start = 3
	if Validate(r, 10.0004) == nil {
		t.Fatal("overlap accepted")
	}
}

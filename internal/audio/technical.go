package audio

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/angels-you/air/models"
)

// Silence detection settings.
const (
	SilenceThresholdDB = -60.0 // dBFS
	SilenceMinDuration = 0.5   // seconds

	// ClipCeilingDB is the sample peak from which samples at the peak
	// count as clipped; ClipMinSamples of them mean clipping
	ClipCeilingDB  = -0.1
	ClipMinSamples = 4
)

// Measure decodes the original once, without any normalization, through
// ebur128 (integrated, LRA, momentary and short-term maxima, sample and
// true peak), astats (RMS, DC offset, peak counts, noise floor),
// silencedetect and, for stereo, aphasemeter (stereo correlation). work
// is a folder of the job for the frame metadata file.
func (a *Tools) Measure(ctx context.Context, path string, p *Probe, work string) (*models.Technical, error) {
	meta := filepath.Join(work, "measure-meta.txt")
	defer os.Remove(meta)

	chain := []string{
		"ebur128=metadata=1:peak=sample+true",
		"astats=metadata=0",
		fmt.Sprintf("silencedetect=n=%gdB:d=%g", SilenceThresholdDB, SilenceMinDuration),
	}

	stereo := p.Channels == 2
	if stereo {
		chain = append(chain, "aphasemeter=video=0")
	}

	// the metadata file path goes through the filter graph syntax: a path
	// with a special character is not written (job folders never have one)
	if !strings.ContainsAny(meta, `\':,;[]= "`) {
		chain = append(chain, "ametadata=mode=print:file="+meta)
	}

	args := []string{
		"-nostdin", "-hide_banner", "-nostats",
		"-protocol_whitelist", "file",
		"-i", path,
		"-map", "0:a:0",
		"-af", strings.Join(chain, ","),
		"-f", "null", "-",
	}

	var stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, a.FFmpeg, args...)
	cmd.Stderr = &stderr

	err := cmd.Run()
	if err != nil {
		if ctx.Err() != nil {
			return nil, models.NewError(models.CodeTimeout, "ffmpeg measurement stopped", true, ctx.Err())
		}

		return nil, models.NewError(models.CodeInvalidAudio, "ffmpeg cannot decode the audio", false, fmt.Errorf("%w: %s", err, Tail(stderr.String())))
	}

	t := Base(p)
	ParseMeasure(stderr.String(), t, p.Duration)

	frames, ferr := readFrames(meta)
	if ferr == nil {
		frames.apply(t, stereo)
	}

	derive(t)
	return t, nil
}

// Base is the technical block of the probe alone.
func Base(p *Probe) *models.Technical {
	t := &models.Technical{
		Format:        p.Format,
		Codec:         p.Codec,
		ChannelLayout: p.ChannelLayout,
		Metadata:      p.Tags,
		Artwork:       p.Artwork,
		Source:        "ffmpeg",
	}

	if p.Artwork == nil {
		t.Artwork = &models.Artwork{Present: false}
	}

	t.Duration = ptr(round3(p.Duration))
	if p.Bitrate > 0 {
		t.Bitrate = ptr(p.Bitrate)
	}
	if p.SampleRate > 0 {
		t.SampleRate = ptr(p.SampleRate)
	}
	if p.BitDepth > 0 {
		t.BitDepth = ptr(p.BitDepth)
	}
	if p.Channels > 0 {
		t.Channels = ptr(p.Channels)
	}
	t.Lossless = ptr(p.Lossless())

	if t.ChannelLayout == "" {
		switch p.Channels {
		case 1:
			t.ChannelLayout = "mono"
		case 2:
			t.ChannelLayout = "stereo"
		}
	}

	return t
}

var (
	reIntegrated = regexp.MustCompile(`(?s)Integrated loudness:\s*I:\s*(-?[\d.]+|-inf) LUFS\s*Threshold:\s*(-?[\d.]+|-inf) LUFS`)
	reLRA        = regexp.MustCompile(`(?s)Loudness range:\s*LRA:\s*(-?[\d.]+) LU`)
	reSamplePeak = regexp.MustCompile(`(?s)Sample peak:\s*Peak:\s*(-?[\d.]+|-inf) dBFS`)
	reTruePeak   = regexp.MustCompile(`(?s)True peak:\s*Peak:\s*(-?[\d.]+|-inf) dBFS`)
	reSilence    = regexp.MustCompile(`silence_(start|end): (-?[\d.]+)`)
	reAstats     = regexp.MustCompile(`\[Parsed_astats_\d+ @ [^\]]+\] (.+?): (.+)`)
)

// ParseMeasure reads the ffmpeg log: the ebur128 summary, the Overall
// block of astats and the silences.
func ParseMeasure(log string, t *models.Technical, duration float64) {
	l := &models.Loudness{}

	if m := reIntegrated.FindStringSubmatch(log); m != nil {
		l.IntegratedLUFS = finite(m[1])
		l.IntegratedThresold = finite(m[2])
	}

	if m := reLRA.FindStringSubmatch(log); m != nil {
		l.LRA = finite(m[1])
	}

	if m := reSamplePeak.FindStringSubmatch(log); m != nil {
		l.SamplePeakDBFS = finite(m[1])
	}

	if m := reTruePeak.FindStringSubmatch(log); m != nil {
		l.TruePeakDBTP = finite(m[1])
	}

	// astats: the values after the "Overall" line (a line without a
	// colon); the per channel blocks come before it
	stats := map[string]string{}
	overall := false
	for _, line := range strings.Split(log, "\n") {
		line = strings.TrimRight(line, "\r")
		if !strings.Contains(line, "[Parsed_astats_") {
			continue
		}

		if strings.HasSuffix(strings.TrimSpace(line), "] Overall") {
			overall = true
			continue
		}

		if m := reAstats.FindStringSubmatch(line); overall && m != nil {
			stats[strings.TrimSpace(m[1])] = strings.TrimSpace(m[2])
		}
	}

	q := &models.Quality{}
	if v, ok := stats["RMS level dB"]; ok {
		l.RMSDBFS = finite(v)
	}

	if v, ok := stats["DC offset"]; ok {
		q.DCOffset = finite(v)
	}

	if v, ok := stats["Noise floor dB"]; ok {
		q.NoiseFloorDBFS = finite(v)
	}

	peak := finite(stats["Peak level dB"])
	if l.SamplePeakDBFS == nil {
		l.SamplePeakDBFS = peak
	}

	if peak != nil {
		clipped := int64(0)
		if *peak >= ClipCeilingDB {
			n := finite(stats["Abs Peak count"])
			if n == nil {
				n = finite(stats["Peak count"])
			}
			if n != nil {
				clipped = int64(*n)
			}
		}

		q.ClippedSamples = ptr(clipped)
		q.Clipping = ptr(clipped >= ClipMinSamples)
	}

	t.Loudness = l
	t.Quality = q
	t.Silence = parseSilence(log, duration)
}

// parseSilence sums the silences and finds the ones at the edges; an
// unclosed silence lasts until the end.
func parseSilence(log string, duration float64) *models.Silence {
	s := &models.Silence{ThresholdDB: SilenceThresholdDB, MinDuration: SilenceMinDuration}

	type span struct{ start, end float64 }
	var spans []span
	open := -1.0

	for _, m := range reSilence.FindAllStringSubmatch(log, -1) {
		v, err := strconv.ParseFloat(m[2], 64)
		if err != nil {
			continue
		}

		switch m[1] {
		case "start":
			open = max(v, 0)
		case "end":
			if open >= 0 {
				spans = append(spans, span{open, v})
				open = -1
			}
		}
	}

	if open >= 0 && duration > open {
		spans = append(spans, span{open, duration})
	}

	start, end, total := 0.0, 0.0, 0.0
	for _, sp := range spans {
		total += sp.end - sp.start

		if sp.start <= 0.01 {
			start = sp.end
		}

		if duration > 0 && sp.end >= duration-0.05 {
			end = sp.end - sp.start
		}
	}

	s.Start = ptr(round3(start))
	s.End = ptr(round3(end))
	s.Total = ptr(round3(total))
	return s
}

// frames are the maxima and means of the per frame metadata.
type frames struct {
	envelope             []float64
	momentary, shortTerm *float64
	phaseSum             float64
	phaseN               int
}

// readFrames reads the ametadata print file line by line.
func readFrames(path string) (*frames, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	out := &frames{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)

	for sc.Scan() {
		key, value, ok := strings.Cut(sc.Text(), "=")
		if !ok {
			continue
		}

		v, err := strconv.ParseFloat(value, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}

		switch key {
		case "lavfi.r128.M":
			out.envelope = append(out.envelope, math.Min(1, math.Pow(10, v/20)))
			if v > -70 && (out.momentary == nil || v > *out.momentary) {
				out.momentary = ptr(v)
			}
		case "lavfi.r128.S":
			if v > -70 && (out.shortTerm == nil || v > *out.shortTerm) {
				out.shortTerm = ptr(v)
			}
		case "lavfi.aphasemeter.phase":
			out.phaseSum += v
			out.phaseN++
		}
	}

	return out, sc.Err()
}

// apply puts the frame values into t.
func (a *frames) apply(t *models.Technical, stereo bool) {
	// Momentary loudness uses a 400 ms window. The first three 100 ms
	// frames contain the meter's startup value, including on loud tracks.
	if len(a.envelope) >= 4 {
		t.Envelope = a.envelope[3:]
	}

	if t.Loudness != nil {
		t.Loudness.MomentaryMaxLUFS = round1p(a.momentary)
		t.Loudness.ShortTermMaxLUFS = round1p(a.shortTerm)
	}

	if stereo && a.phaseN > 0 && t.Quality != nil {
		t.Quality.StereoCorrelation = ptr(math.Round(a.phaseSum/float64(a.phaseN)*1000) / 1000)
	}
}

// derive computes the dynamics from the measurements.
func derive(t *models.Technical) {
	l := t.Loudness
	if l == nil {
		return
	}

	d := &models.Dynamics{}
	if l.SamplePeakDBFS != nil && l.RMSDBFS != nil {
		d.CrestFactorDB = ptr(math.Round((*l.SamplePeakDBFS-*l.RMSDBFS)*100) / 100)
	}

	if l.TruePeakDBTP != nil && l.IntegratedLUFS != nil {
		d.PLRDB = ptr(math.Round((*l.TruePeakDBTP-*l.IntegratedLUFS)*100) / 100)
	}

	t.Dynamics = d
}

// finite is the number of s, nil for -inf, nan or text.
func finite(s string) *float64 {
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}

	return &v
}

// round1p rounds a pointer to 0.1.
func round1p(v *float64) *float64 {
	if v == nil {
		return nil
	}

	return ptr(math.Round(*v*10) / 10)
}

// ptr is v as a pointer.
func ptr[T any](v T) *T {
	return &v
}

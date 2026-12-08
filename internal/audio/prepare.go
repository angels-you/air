package audio

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/angels-you/air/models"
	"github.com/angels-you/air/models/section"
)

// Spec is one derived audio file a provider asks for. Zero values keep
// the source: SampleRate 0 keeps the rate, Channels 0 the channels,
// Duration 0 the whole track. A Spec holds a slice: compare two by Name.
type Spec struct {
	Codec      string  // wav (pcm 16 bit), flac, mp3
	SampleRate int     // Hz
	Channels   int     // 1 or 2
	Bitrate    int     // kbit/s, mp3 only
	Start      float64 // seconds
	Duration   float64 // seconds
	Source     string  // empty: the original; else a local file of the job (a stem)
	Label      string  // file name prefix, default audio (vocals for a stem)

	// Keep are the parts of the source to join into a condensed version,
	// empty: all of it. The Preparer merges them and cuts them to the
	// track; Start and Duration are not used with them.
	Keep []Range
}

// The standard files of the specification.
var (
	WAV44Stereo = Spec{Codec: "wav", SampleRate: 44100, Channels: 2}
	WAV44Mono   = Spec{Codec: "wav", SampleRate: 44100, Channels: 1}
	WAV48Stereo = Spec{Codec: "wav", SampleRate: 48000, Channels: 2}
	WAV48Mono   = Spec{Codec: "wav", SampleRate: 48000, Channels: 1}
	WAV32Mono   = Spec{Codec: "wav", SampleRate: 32000, Channels: 1}
	WAV22Mono   = Spec{Codec: "wav", SampleRate: 22050, Channels: 1}
	WAV16Mono   = Spec{Codec: "wav", SampleRate: 16000, Channels: 1}
	MP3128      = Spec{Codec: "mp3", Bitrate: 128}
	Preview30   = Spec{Codec: "mp3", Bitrate: 128, Duration: 30, Label: "preview"}
)

// Name is the file name of the spec: audio_44100_stereo.wav,
// audio_128.mp3, preview_30s.mp3, audio_16000_mono_60s_30s.wav for a
// clip at 60 s of 30 s, audio_48000_mono_condensed_92.4s_1a2b3c4d.wav
// for a keep list of 92.4 s (the digits tell two lists apart).
func (a Spec) Name() string {
	label := a.Label
	if label == "" {
		label = "audio"
	}

	parts := []string{label}
	if a.Label == "preview" && a.Start == 0 && a.Duration > 0 {
		return fmt.Sprintf("preview_%ss.%s", num(a.Duration), a.Codec)
	}

	if a.SampleRate > 0 {
		parts = append(parts, strconv.Itoa(a.SampleRate))
	}

	switch a.Channels {
	case 1:
		parts = append(parts, "mono")
	case 2:
		parts = append(parts, "stereo")
	}

	if a.Codec == "mp3" && a.Bitrate > 0 {
		parts = append(parts, strconv.Itoa(a.Bitrate))
	}

	if a.Duration > 0 {
		parts = append(parts, num(a.Start)+"s", num(a.Duration)+"s")
	}

	if len(a.Keep) > 0 {
		parts = append(parts, keepName(Merge(a.Keep, 0)))
	}

	return strings.Join(parts, "_") + "." + a.Codec
}

// num formats seconds without a trailing .0.
func num(v float64) string {
	return strconv.FormatFloat(math.Round(v*10)/10, 'f', -1, 64)
}

// MIME of the spec codec.
func (a Spec) MIME() string {
	switch a.Codec {
	case "wav":
		return "audio/wav"
	case "flac":
		return "audio/flac"
	case "mp3":
		return "audio/mpeg"
	}

	return "application/octet-stream"
}

// File is one prepared file.
type File struct {
	Path     string
	Spec     Spec
	Size     int64
	Duration float64 // seconds of audio in the file
	Elapsed  time.Duration

	// Keep are the parts of the source the file is joined from, in the
	// order of time (a condensed file); empty: one part from Spec.Start
	Keep []Range
}

// Preparer makes the derived files of one job, each at most once even
// when providers ask at the same time, and keeps them for the other
// providers. Files live in Dir/prepared and go with the job folder.
type Preparer struct {
	Tools    *Tools
	Original string // read only
	Probe    *Probe
	Dir      string // the job folder

	// Context bounds every conversion: the job, not the first provider
	// that asked, so a provider timeout does not cancel another's file
	Context context.Context

	mu    sync.Mutex
	cache map[string]*prepared
}

// prepared is one file: made once, waited for by everybody.
type prepared struct {
	done chan struct{}
	out  *File
	err  error
}

// Get is the file of spec, made on the first call. A keep list is first
// merged and cut to the track, so the same parts are the same file
// however they were written.
func (a *Preparer) Get(ctx context.Context, spec Spec) (*File, error) {
	if spec.Source == "" && a.original(spec) {
		return &File{Path: a.Original, Spec: spec, Duration: a.Probe.Duration}, nil
	}

	if len(spec.Keep) > 0 {
		spec.Keep = Merge(spec.Keep, a.Probe.Duration)
		if len(spec.Keep) == 0 {
			return nil, models.NewError(models.CodeConversionFailed, "the keep list has no part inside the track", false, nil)
		}
	}

	key := spec.Source + "|" + spec.Name()

	a.mu.Lock()
	if a.cache == nil {
		a.cache = map[string]*prepared{}
	}

	c, ok := a.cache[key]
	if !ok {
		c = &prepared{done: make(chan struct{})}
		a.cache[key] = c
	}
	a.mu.Unlock()

	if !ok {
		go a.run(key, spec, c)
	}

	select {
	case <-c.done:
		return c.out, c.err
	case <-ctx.Done():
		return nil, models.NewError(models.CodeTimeout, "audio preparation wait stopped", true, ctx.Err())
	}
}

// original reports a spec the original already satisfies.
func (a *Preparer) original(spec Spec) bool {
	return spec.Codec == "" && spec.SampleRate == 0 && spec.Channels == 0 && spec.Duration == 0 && len(spec.Keep) == 0
}

// run makes one file under the job context.
func (a *Preparer) run(key string, spec Spec, c *prepared) {
	ctx := a.Context
	if ctx == nil {
		ctx = context.Background()
	}

	c.out, c.err = a.convert(ctx, spec)

	// a cancelled conversion is not kept: the next caller tries again
	if c.err != nil && ctx.Err() != nil {
		a.mu.Lock()
		if a.cache[key] == c {
			delete(a.cache, key)
		}
		a.mu.Unlock()
	}

	close(c.done)
}

// Done are the files made so far.
func (a *Preparer) Done() []*File {
	a.mu.Lock()
	defer a.mu.Unlock()

	var out []*File
	for _, c := range a.cache {
		select {
		case <-c.done:
			if c.out != nil {
				out = append(out, c.out)
			}
		default:
		}
	}

	return out
}

// convert runs ffmpeg into Dir/prepared.
func (a *Preparer) convert(ctx context.Context, spec Spec) (*File, error) {
	started := time.Now()

	dir := filepath.Join(a.Dir, "prepared")
	err := os.MkdirAll(dir, 0o700)
	if err != nil {
		return nil, models.NewError(models.CodeInternal, "cannot create the prepared folder", true, err)
	}

	src := a.Original
	if spec.Source != "" {
		src = spec.Source
	}

	name := spec.Name()
	if spec.Source != "" && spec.Label == "" {
		name = strings.TrimSuffix(filepath.Base(spec.Source), filepath.Ext(spec.Source)) + "_" + name
	}
	dst := filepath.Join(dir, name)

	args, err := a.Args(spec, src, dst)
	if err != nil {
		return nil, err
	}

	var stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, a.Tools.FFmpeg, args...)
	cmd.Stderr = &stderr

	err = cmd.Run()
	if err != nil {
		os.Remove(dst)

		if ctx.Err() != nil {
			return nil, models.NewError(models.CodeTimeout, "audio preparation stopped", true, ctx.Err())
		}

		return nil, models.NewError(models.CodeConversionFailed, "ffmpeg cannot make "+spec.Name(), false, fmt.Errorf("%w: %s", err, Tail(stderr.String())))
	}

	st, err := os.Stat(dst)
	if err != nil {
		return nil, models.NewError(models.CodeConversionFailed, "prepared file is missing", false, err)
	}

	dur := a.Probe.Duration - spec.Start
	if spec.Duration > 0 && spec.Duration < dur {
		dur = spec.Duration
	}
	if len(spec.Keep) > 0 {
		dur = Total(spec.Keep)
	}

	return &File{Path: dst, Spec: spec, Size: st.Size(), Duration: max(dur, 0), Elapsed: time.Since(started), Keep: spec.Keep}, nil
}

// Args is the ffmpeg command line: the first audio stream only, no
// video, cover or subtitles, no loudness change, local files only. A
// keep list is one run too: its parts are cut and joined by a filter
// graph (keepFilter) before the resampling.
func (a *Preparer) Args(spec Spec, src, dst string) ([]string, error) {
	args := []string{"-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file"}

	keep := Merge(spec.Keep, 0)
	if len(keep) > 0 && (spec.Start > 0 || spec.Duration > 0) {
		return nil, models.NewError(models.CodeInternal, "a keep list with a start or a duration", false, nil)
	}

	if spec.Start > 0 {
		args = append(args, "-ss", num3(spec.Start))
	}

	args = append(args, "-i", src)

	if spec.Duration > 0 {
		args = append(args, "-t", num3(spec.Duration))
	}

	if len(keep) > 0 {
		duration := 0.0
		if a.Probe != nil {
			duration = a.Probe.Duration
		}

		args = append(args, "-filter_complex", keepFilter(keep, duration), "-map", "[out]", "-vn", "-sn", "-dn", "-map_metadata", "-1")
	} else {
		args = append(args, "-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1")
	}

	if spec.SampleRate > 0 {
		args = append(args, "-ar", strconv.Itoa(spec.SampleRate))
	}

	if spec.Channels > 0 {
		args = append(args, "-ac", strconv.Itoa(spec.Channels))
	}

	switch spec.Codec {
	case "wav":
		args = append(args, "-c:a", "pcm_s16le", "-f", "wav")
	case "flac":
		args = append(args, "-c:a", "flac", "-f", "flac")
	case "mp3":
		bitrate := spec.Bitrate
		if bitrate <= 0 {
			bitrate = 192
		}
		args = append(args, "-c:a", "libmp3lame", "-b:a", strconv.Itoa(bitrate)+"k", "-f", "mp3")
	default:
		return nil, models.NewError(models.CodeInternal, "unknown audio codec "+spec.Codec, false, nil)
	}

	return append(args, "-y", dst), nil
}

// num3 formats seconds for ffmpeg.
func num3(v float64) string {
	return strconv.FormatFloat(v, 'f', 3, 64)
}

// Window modes of a partial analysis.
const (
	WindowFull    = "full"
	WindowStart   = "start"
	WindowMiddle  = "middle"
	WindowEnd     = "end"
	WindowChorus  = "chorus"
	WindowUniform = "uniform"
)

// Windows are the fragments to analyze of a track of duration seconds:
// one window of length for start, middle, end and chorus (the first
// chorus of structure, else the middle), count evenly spread windows for
// uniform, the whole track for full or a track shorter than length.
func Windows(duration float64, mode string, length float64, count int, structure []models.Section) []models.AnalyzedSegment {
	if duration <= 0 {
		return nil
	}

	if mode == WindowFull || length <= 0 || duration <= length {
		return []models.AnalyzedSegment{{Start: 0, End: round3(duration), Label: WindowFull}}
	}

	one := func(start float64, label string) []models.AnalyzedSegment {
		start = math.Max(0, math.Min(start, duration-length))
		return []models.AnalyzedSegment{{Start: round3(start), End: round3(start + length), Label: label}}
	}

	switch mode {
	case WindowStart:
		return one(0, mode)
	case WindowEnd:
		return one(duration-length, mode)
	case WindowChorus:
		for _, s := range structure {
			if s.Label == section.Chorus {
				return one(s.Start, mode)
			}
		}

		return one((duration-length)/2, WindowMiddle)
	case WindowUniform:
		count = max(count, 1)
		if float64(count)*length >= duration {
			return []models.AnalyzedSegment{{Start: 0, End: round3(duration), Label: WindowFull}}
		}

		step := (duration - length) / float64(max(count-1, 1))
		out := make([]models.AnalyzedSegment, 0, count)
		for i := range count {
			start := step * float64(i)
			if count == 1 {
				start = (duration - length) / 2
			}
			out = append(out, models.AnalyzedSegment{Start: round3(start), End: round3(start + length), Label: fmt.Sprintf("uniform_%d", i+1)})
		}

		return out
	}

	return one((duration-length)/2, WindowMiddle)
}

// round3 rounds to milliseconds.
func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

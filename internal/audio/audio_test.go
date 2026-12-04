package audio

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/angels-you/air/models"
)

func code(err error) string {
	var e *models.ProviderError
	if errors.As(err, &e) {
		return e.Code
	}
	return ""
}

func needFFmpeg(t *testing.T) {
	t.Helper()
	for _, bin := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(bin); err != nil {
			t.Skip(bin + " is not in PATH")
		}
	}
}

// lavfi writes a generated signal: never artist music.
func lavfi(t *testing.T, name string, args ...string) string {
	t.Helper()
	needFFmpeg(t)
	path := filepath.Join(t.TempDir(), name)
	full := append([]string{"-hide_banner", "-loglevel", "error", "-nostdin"}, args...)
	full = append(full, path)
	if out, err := exec.Command("ffmpeg", full...).CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg: %v %s", err, out)
	}
	return path
}

const flacProbe = `{
 "streams": [
  {"index":0,"codec_name":"flac","codec_type":"audio","sample_fmt":"s32","sample_rate":"44100","channels":2,"channel_layout":"stereo","bits_per_raw_sample":"24","duration":"215.430000","tags":{"TITLE":"Stream Title","ENCODER":"x"}},
  {"index":1,"codec_name":"mjpeg","codec_type":"video","width":600,"height":600,"disposition":{"attached_pic":1}}
 ],
 "format": {"format_name":"flac","duration":"215.430000","bit_rate":"1320000","tags":{"TITLE":"It's All Right","ARTIST":"TFNY"}}
}`

const mp3Probe = `{
 "streams": [{"codec_name":"mp3","codec_type":"audio","sample_fmt":"fltp","sample_rate":"48000","channels":1,"channel_layout":"mono","bit_rate":"128000","bits_per_raw_sample":"16"}],
 "format": {"format_name":"mp3","duration":"10.0"}
}`

const m4aProbe = `{
 "streams": [{"codec_name":"aac","codec_type":"audio","sample_rate":"44100","channels":2,"bit_rate":"256000"}],
 "format": {"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"30.5","bit_rate":"260000"}
}`

const mp4VideoProbe = `{
 "streams": [
  {"codec_name":"h264","codec_type":"video","width":1920,"height":1080},
  {"codec_name":"aac","codec_type":"audio","sample_rate":"48000","channels":2}
 ],
 "format": {"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"12"}
}`

const alacProbe = `{
 "streams": [{"codec_name":"alac","codec_type":"audio","sample_rate":"96000","channels":2,"bits_per_raw_sample":"24"}],
 "format": {"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"12"}
}`

const wavProbe = `{
 "streams": [{"codec_name":"pcm_s16le","codec_type":"audio","sample_rate":"16000","channels":1,"bits_per_sample":16,"duration":"3.000000"}],
 "format": {"format_name":"wav","duration":"N/A"}
}`

func TestParseProbeFLAC(t *testing.T) {
	p, err := ParseProbe([]byte(flacProbe))
	if err != nil {
		t.Fatal(err)
	}
	if p.Format != "flac" || p.Ext != "flac" || p.MIME != "audio/flac" || p.Codec != "flac" {
		t.Errorf("container: %+v", p)
	}
	if p.Duration != 215.43 || p.SampleRate != 44100 || p.Channels != 2 || p.ChannelLayout != "stereo" || p.BitDepth != 24 || p.Bitrate != 1320000 {
		t.Errorf("stream: %+v", p)
	}
	if !p.Lossless() || p.HasVideo {
		t.Error("lossless / video")
	}
	if p.Artwork == nil || !p.Artwork.Present || p.Artwork.Codec != "mjpeg" || *p.Artwork.Width != 600 {
		t.Errorf("artwork: %+v", p.Artwork)
	}
	if p.Tags["title"] != "It's All Right" || p.Tags["artist"] != "TFNY" || p.Tags["encoder"] != "x" {
		t.Errorf("tags (container first, lower case): %v", p.Tags)
	}
}

func TestParseProbeFormats(t *testing.T) {
	cases := []struct {
		name, json, format, mime string
		bitDepth                 int
		lossless, video          bool
		bitrate                  int64
	}{
		{"mp3", mp3Probe, "mp3", "audio/mpeg", 0, false, false, 128000},
		{"m4a", m4aProbe, "m4a", "audio/mp4", 0, false, false, 260000},
		{"mp4 video", mp4VideoProbe, "mp4", "video/mp4", 0, false, true, 0},
		{"alac", alacProbe, "m4a", "audio/mp4", 24, true, false, 0},
		{"wav", wavProbe, "wav", "audio/wav", 16, true, false, 0},
	}

	for _, c := range cases {
		p, err := ParseProbe([]byte(c.json))
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if p.Format != c.format || p.MIME != c.mime || p.BitDepth != c.bitDepth || p.Lossless() != c.lossless || p.HasVideo != c.video || p.Bitrate != c.bitrate {
			t.Errorf("%s: %+v", c.name, p)
		}
	}

	// the duration of the stream when the container has none
	p, _ := ParseProbe([]byte(wavProbe))
	if p.Duration != 3 {
		t.Errorf("wav duration %v", p.Duration)
	}
}

func TestParseProbeInvalid(t *testing.T) {
	cases := map[string]string{
		"not json":    `{`,
		"no audio":    `{"streams":[{"codec_type":"video","codec_name":"h264"}],"format":{"format_name":"mp4","duration":"1"}}`,
		"no duration": `{"streams":[{"codec_type":"audio","codec_name":"mp3","sample_rate":"44100","channels":2}],"format":{"format_name":"mp3"}}`,
		"no rate":     `{"streams":[{"codec_type":"audio","codec_name":"mp3","channels":2}],"format":{"format_name":"mp3","duration":"1"}}`,
		"no channels": `{"streams":[{"codec_type":"audio","codec_name":"mp3","sample_rate":"44100"}],"format":{"format_name":"mp3","duration":"1"}}`,
	}
	for name, data := range cases {
		if _, err := ParseProbe([]byte(data)); code(err) != models.CodeInvalidAudio {
			t.Errorf("%s: %v", name, err)
		}
	}

	_, err := ParseProbe([]byte(`{"streams":[{"codec_type":"audio","codec_name":"x","sample_rate":"44100","channels":2}],"format":{"format_name":"image2","duration":"1"}}`))
	if code(err) != models.CodeUnsupportedFormat {
		t.Errorf("unsupported container: %v", err)
	}
}

// the real ffprobe, not the extension, decides the format
func TestProbeIgnoresExtension(t *testing.T) {
	path := lavfi(t, "song.mp3", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "flac", "-f", "flac")

	p, err := (&Tools{FFmpeg: "ffmpeg", FFprobe: "ffprobe"}).Probe(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}
	if p.Format != "flac" || p.Codec != "flac" || math.Abs(p.Duration-1) > 0.05 {
		t.Errorf("probe = %+v", p)
	}

	junk := filepath.Join(t.TempDir(), "junk.flac")
	os.WriteFile(junk, []byte("this is not audio at all"), 0o600)
	if _, err := (&Tools{FFmpeg: "ffmpeg", FFprobe: "ffprobe"}).Probe(context.Background(), junk); code(err) != models.CodeInvalidAudio {
		t.Errorf("junk: %v", err)
	}
}

const handLog = `[Parsed_ebur128_0 @ 0x1] Summary:

  Integrated loudness:
    I:         -14.2 LUFS
    Threshold: -24.5 LUFS

  Loudness range:
    LRA:         6.5 LU
    Threshold: -34.6 LUFS

  Sample peak:
    Peak:       -1.2 dBFS

  True peak:
    Peak:       -1.0 dBFS
[Parsed_astats_1 @ 0x2] Channel: 1
[Parsed_astats_1 @ 0x2] RMS level dB: -99.0
[Parsed_astats_1 @ 0x2] Overall
[Parsed_astats_1 @ 0x2] DC offset: 0.000100
[Parsed_astats_1 @ 0x2] Peak level dB: -1.300000
[Parsed_astats_1 @ 0x2] RMS level dB: -16.800000
[Parsed_astats_1 @ 0x2] Peak count: 2.000000
[Parsed_astats_1 @ 0x2] Noise floor dB: -inf
[silencedetect @ 0x3] silence_start: 0
[silencedetect @ 0x3] silence_end: 0.12 | silence_duration: 0.12
[silencedetect @ 0x3] silence_start: 100
[silencedetect @ 0x3] silence_end: 100.1 | silence_duration: 0.1
[silencedetect @ 0x3] silence_start: 214.58
`

func TestParseMeasureHand(t *testing.T) {
	tech := &models.Technical{}
	ParseMeasure(handLog, tech, 215.43)

	l, q, s := tech.Loudness, tech.Quality, tech.Silence
	eq := func(name string, p *float64, want float64) {
		if p == nil || math.Abs(*p-want) > 1e-6 {
			t.Errorf("%s = %v, want %v", name, p, want)
		}
	}

	eq("integrated", l.IntegratedLUFS, -14.2)
	eq("threshold", l.IntegratedThresold, -24.5)
	eq("lra", l.LRA, 6.5)
	eq("sample peak", l.SamplePeakDBFS, -1.2)
	eq("true peak", l.TruePeakDBTP, -1.0)
	eq("rms (overall, not channel)", l.RMSDBFS, -16.8)
	eq("dc offset", q.DCOffset, 0.0001)
	if q.NoiseFloorDBFS != nil {
		t.Error("-inf must be null")
	}
	if q.Clipping == nil || *q.Clipping || q.ClippedSamples == nil || *q.ClippedSamples != 0 {
		t.Errorf("a -1.3 dB peak is not clipping: %+v", q)
	}

	eq("silence start", s.Start, 0.12)
	eq("silence end", s.End, 0.85)
	eq("silence total", s.Total, 0.12+0.1+0.85)
	if s.ThresholdDB != SilenceThresholdDB {
		t.Error("threshold")
	}
}

func TestParseMeasureClippingAndSilent(t *testing.T) {
	tech := &models.Technical{}
	ParseMeasure(`[Parsed_astats_1 @ 0x2] Overall
[Parsed_astats_1 @ 0x2] Peak level dB: 0.000000
[Parsed_astats_1 @ 0x2] Peak count: 1440.000000
[Parsed_astats_1 @ 0x2] Abs Peak count: 900.000000
`, tech, 3)
	if !*tech.Quality.Clipping || *tech.Quality.ClippedSamples != 900 {
		t.Errorf("clipping: %+v", tech.Quality)
	}
	if tech.Loudness.SamplePeakDBFS == nil || *tech.Loudness.SamplePeakDBFS != 0 {
		t.Error("sample peak from astats when ebur128 has none")
	}

	// digital silence: unknown, never 0
	silent := &models.Technical{}
	ParseMeasure(`  Integrated loudness:
    I:         -70.0 LUFS
    Threshold: -inf LUFS
  Sample peak:
    Peak:       -inf dBFS
`, silent, 5)
	if silent.Loudness.SamplePeakDBFS != nil || silent.Loudness.IntegratedThresold != nil || silent.Loudness.RMSDBFS != nil {
		t.Errorf("silent: %+v", silent.Loudness)
	}
	if silent.Quality.Clipping != nil {
		t.Error("clipping without a peak must be null")
	}
	if *silent.Silence.Total != 0 {
		t.Error("no silencedetect lines")
	}
}

// ParseMeasure on a real ffmpeg log of a generated clipped tone with
// silence at both edges.
func TestParseMeasureRealLog(t *testing.T) {
	needFFmpeg(t)

	cmd := exec.Command("ffmpeg", "-nostdin", "-hide_banner", "-nostats",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=3",
		"-af", "volume=8,adelay=1000|1000,apad=pad_dur=1.5,"+
			"ebur128=metadata=1:peak=sample+true,astats=metadata=0,"+
			fmt.Sprintf("silencedetect=n=%gdB:d=%g", SilenceThresholdDB, SilenceMinDuration),
		"-f", "null", "-")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("%v %s", err, out)
	}

	tech := &models.Technical{}
	ParseMeasure(string(out), tech, 5.5)
	l, q, s := tech.Loudness, tech.Quality, tech.Silence

	if l.IntegratedLUFS == nil || l.LRA == nil || l.TruePeakDBTP == nil || l.SamplePeakDBFS == nil || l.RMSDBFS == nil {
		t.Fatalf("loudness: %+v", l)
	}
	if *l.SamplePeakDBFS < -0.5 || *l.IntegratedLUFS > 0 || *l.IntegratedLUFS < -20 {
		t.Errorf("values: %+v", l)
	}
	if q.DCOffset == nil || q.Clipping == nil || !*q.Clipping || *q.ClippedSamples < ClipMinSamples {
		t.Errorf("a sine amplified 8x clips: %+v", q)
	}
	if s.Start == nil || math.Abs(*s.Start-1) > 0.1 {
		t.Errorf("silence start = %v", s.Start)
	}
	if s.End == nil || math.Abs(*s.End-1.5) > 0.1 {
		t.Errorf("silence end = %v", s.End)
	}
	if s.Total == nil || math.Abs(*s.Total-2.5) > 0.2 {
		t.Errorf("silence total = %v", s.Total)
	}
}

func TestBase(t *testing.T) {
	p, _ := ParseProbe([]byte(mp3Probe))
	tech := Base(p)
	if tech.BitDepth != nil || *tech.Lossless || *tech.Channels != 1 || tech.ChannelLayout != "mono" || tech.Artwork == nil || tech.Artwork.Present {
		t.Errorf("base = %+v", tech)
	}
	p.ChannelLayout = ""
	p.Channels = 2
	if Base(p).ChannelLayout != "stereo" {
		t.Error("layout from channels")
	}
}

func TestWindows(t *testing.T) {
	sg := func(start, end float64, label string) models.AnalyzedSegment {
		return models.AnalyzedSegment{Start: start, End: end, Label: label}
	}

	cases := []struct {
		name     string
		duration float64
		mode     string
		length   float64
		count    int
		sections []models.Section
		want     []models.AnalyzedSegment
	}{
		{"full", 200, WindowFull, 30, 0, nil, []models.AnalyzedSegment{sg(0, 200, "full")}},
		{"short track", 20, WindowStart, 30, 0, nil, []models.AnalyzedSegment{sg(0, 20, "full")}},
		{"no length", 200, WindowMiddle, 0, 0, nil, []models.AnalyzedSegment{sg(0, 200, "full")}},
		{"start", 200, WindowStart, 30, 0, nil, []models.AnalyzedSegment{sg(0, 30, "start")}},
		{"middle", 200, WindowMiddle, 30, 0, nil, []models.AnalyzedSegment{sg(85, 115, "middle")}},
		{"end", 200, WindowEnd, 30, 0, nil, []models.AnalyzedSegment{sg(170, 200, "end")}},
		{"unknown mode", 200, "odd", 30, 0, nil, []models.AnalyzedSegment{sg(85, 115, "middle")}},
		{"chorus", 200, WindowChorus, 30, 0, []models.Section{{Start: 10, Label: "verse"}, {Start: 60, Label: "chorus"}, {Start: 120, Label: "chorus"}}, []models.AnalyzedSegment{sg(60, 90, "chorus")}},
		{"chorus near end", 200, WindowChorus, 30, 0, []models.Section{{Start: 190, Label: "chorus"}}, []models.AnalyzedSegment{sg(170, 200, "chorus")}},
		{"chorus fallback", 200, WindowChorus, 30, 0, nil, []models.AnalyzedSegment{sg(85, 115, "middle")}},
		{"uniform", 200, WindowUniform, 20, 3, nil, []models.AnalyzedSegment{sg(0, 20, "uniform_1"), sg(90, 110, "uniform_2"), sg(180, 200, "uniform_3")}},
		{"uniform one", 200, WindowUniform, 20, 1, nil, []models.AnalyzedSegment{sg(90, 110, "uniform_1")}},
		{"uniform covers all", 50, WindowUniform, 20, 3, nil, []models.AnalyzedSegment{sg(0, 50, "full")}},
	}

	for _, c := range cases {
		got := Windows(c.duration, c.mode, c.length, c.count, c.sections)
		if !slices.Equal(got, c.want) {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}

	if Windows(0, WindowFull, 30, 0, nil) != nil {
		t.Error("no duration")
	}
}

func TestSpecName(t *testing.T) {
	cases := map[string]Spec{
		"audio_44100_stereo.wav":       WAV44Stereo,
		"audio_16000_mono.wav":         WAV16Mono,
		"audio_128.mp3":                MP3128,
		"preview_30s.mp3":              Preview30,
		"audio_16000_mono_60s_30s.wav": {Codec: "wav", SampleRate: 16000, Channels: 1, Start: 60, Duration: 30},
		"vocals_16000_mono.wav":        {Codec: "wav", SampleRate: 16000, Channels: 1, Label: "vocals"},
		"preview_44100_10.5s_30s.mp3":  {Codec: "mp3", SampleRate: 44100, Start: 10.5, Duration: 30, Label: "preview"},
	}
	for want, spec := range cases {
		if got := spec.Name(); got != want {
			t.Errorf("Name = %q, want %q", got, want)
		}
	}
	if WAV16Mono.MIME() != "audio/wav" || MP3128.MIME() != "audio/mpeg" || (Spec{Codec: "flac"}).MIME() != "audio/flac" || (Spec{}).MIME() != "application/octet-stream" {
		t.Error("MIME")
	}
}

func TestPreparerArgs(t *testing.T) {
	p := &Preparer{}
	src := "/tmp/reporter/job-1/orig; rm -rf $HOME `x`.flac"
	dst := "/tmp/reporter/job-1/prepared/audio_16000_mono_5s_10s.wav"

	args, err := p.Args(Spec{Codec: "wav", SampleRate: 16000, Channels: 1, Start: 5, Duration: 10}, src, dst)
	if err != nil {
		t.Fatal(err)
	}

	want := []string{"-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
		"-ss", "5.000", "-i", src, "-t", "10.000",
		"-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1",
		"-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", "-y", dst}
	if !slices.Equal(args, want) {
		t.Errorf("args =\n%q\nwant\n%q", args, want)
	}

	for _, a := range args {
		if a == "sh" || a == "-c" || strings.Contains(a, "loudnorm") || strings.Contains(a, "dynaudnorm") {
			t.Errorf("unsafe or normalizing argument %q", a)
		}
	}

	mp3, _ := p.Args(Spec{Codec: "mp3"}, src, dst)
	if !slices.Contains(mp3, "192k") || !slices.Contains(mp3, "libmp3lame") || slices.Contains(mp3, "-ss") || slices.Contains(mp3, "-ar") {
		t.Errorf("mp3 args = %q", mp3)
	}
	flac, _ := p.Args(Spec{Codec: "flac", Channels: 2}, src, dst)
	if !slices.Contains(flac, "flac") || !slices.Contains(flac, "-ac") {
		t.Errorf("flac args = %q", flac)
	}

	if _, err := p.Args(Spec{Codec: "exe"}, src, dst); err == nil {
		t.Error("unknown codec accepted")
	}
}

// counting wraps ffmpeg in a script that counts its runs.
func counting(t *testing.T) (string, func() int) {
	t.Helper()
	real, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("ffmpeg is not in PATH")
	}

	dir := t.TempDir()
	count := filepath.Join(dir, "count")
	script := filepath.Join(dir, "ffmpeg-counting")
	body := fmt.Sprintf("#!/bin/sh\necho run >> %q\nexec %q \"$@\"\n", count, real)
	if err := os.WriteFile(script, []byte(body), 0o700); err != nil {
		t.Fatal(err)
	}

	return script, func() int {
		data, _ := os.ReadFile(count)
		return strings.Count(string(data), "run")
	}
}

func TestPreparerSingleflight(t *testing.T) {
	src := lavfi(t, "tone.flac", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-ac", "2", "-c:a", "flac")
	bin, runs := counting(t)

	probe := &Probe{Duration: 2, Channels: 2, SampleRate: 44100}
	prep := &Preparer{Tools: &Tools{FFmpeg: bin}, Original: src, Probe: probe, Dir: t.TempDir(), Context: context.Background()}

	var wg sync.WaitGroup
	files := make([]*File, 16)
	errs := make([]error, 16)
	for i := range files {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			files[i], errs[i] = prep.Get(context.Background(), WAV16Mono)
		}(i)
	}
	wg.Wait()

	for i := range files {
		if errs[i] != nil {
			t.Fatalf("Get %d: %v", i, errs[i])
		}
		if files[i] != files[0] {
			t.Error("callers got different files")
		}
	}
	if n := runs(); n != 1 {
		t.Errorf("ffmpeg ran %d times for one spec", n)
	}

	f := files[0]
	if filepath.Base(f.Path) != "audio_16000_mono.wav" || f.Size == 0 || f.Duration != 2 || filepath.Dir(f.Path) != filepath.Join(prep.Dir, "prepared") {
		t.Errorf("file = %+v", f)
	}

	p2, err := (&Tools{FFmpeg: "ffmpeg", FFprobe: "ffprobe"}).Probe(context.Background(), f.Path)
	if err != nil || p2.SampleRate != 16000 || p2.Channels != 1 || p2.Codec != "pcm_s16le" {
		t.Errorf("prepared probe = %+v %v", p2, err)
	}

	// another spec converts once more; the original needs no conversion
	if _, err := prep.Get(context.Background(), Spec{Codec: "wav", SampleRate: 16000, Channels: 1, Start: 0.5, Duration: 1}); err != nil {
		t.Fatal(err)
	}
	orig, err := prep.Get(context.Background(), Spec{})
	if err != nil || orig.Path != src {
		t.Errorf("original = %+v %v", orig, err)
	}
	if n := runs(); n != 2 {
		t.Errorf("ffmpeg runs = %d, want 2", n)
	}
	if len(prep.Done()) != 2 {
		t.Errorf("Done = %d", len(prep.Done()))
	}

	// the waiting caller gives up on its own context
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := prep.Get(ctx, WAV48Stereo); code(err) != models.CodeTimeout {
		t.Errorf("cancelled wait: %v", err)
	}
}

func TestPreparerConversionFailed(t *testing.T) {
	needFFmpeg(t)
	junk := filepath.Join(t.TempDir(), "junk.flac")
	os.WriteFile(junk, []byte("not audio"), 0o600)

	prep := &Preparer{Tools: &Tools{FFmpeg: "ffmpeg"}, Original: junk, Probe: &Probe{Duration: 1}, Dir: t.TempDir()}
	_, err := prep.Get(context.Background(), WAV16Mono)
	if code(err) != models.CodeConversionFailed {
		t.Errorf("junk: %v", err)
	}
	if _, serr := os.Stat(filepath.Join(prep.Dir, "prepared", WAV16Mono.Name())); !errors.Is(serr, os.ErrNotExist) {
		t.Error("failed conversion left a file")
	}
}

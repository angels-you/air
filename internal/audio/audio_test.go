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

// binary tags are not tags: the private frames of DJ software and taggers
func TestText(t *testing.T) {
	cases := []struct {
		key, value string
		want       bool
	}{
		{"title", "It's All Right", true},
		{"lyrics-eng", "line one\nline two\r\n\tthree", true},
		{"comment", `a path C:\x1 with one escape`, true},
		{"itunsmpb", " 00000000 00000210 000007E8 00000000009B8BD8", true},
		{"artist", "Земфира", true},
		{"id3v2_priv.traktor4", `DMRT\x8d\x86\x01\x00\x02`, false},
		{"id3v2_priv.http://www.cdtag.com", `\x01\x01@<\xb3\x00`, false},
		{"id3v2_priv.www.amazon.com", "plain text owner data", false},
		{"comment", `ATADE\x86\x01\x00\x18`, false},
		{"comment", "bell\x07", false},
		{"comment", "bad \xff utf8", false},
		{"comment", "   ", false},
	}

	for _, c := range cases {
		if got := Text(c.key, c.value); got != c.want {
			t.Errorf("Text(%q, %q) = %v, want %v", c.key, c.value, got, c.want)
		}
	}
}

// a file tagged by Traktor and CDTag keeps only its readable tags
func TestProbeDropsBinaryTags(t *testing.T) {
	path := lavfi(t, "tagged.mp3", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
		"-metadata", `id3v2_priv.traktor4=DMRT\x8d\x86\x01\x00\x02\x00\x00\x00RDH`,
		"-metadata", `id3v2_priv.http://www.cdtag.com=\x01\x01@<\xb3\x00`,
		"-metadata", "title=Synthetic Tone", "-c:a", "libmp3lame")

	p, err := (&Tools{FFmpeg: "ffmpeg", FFprobe: "ffprobe"}).Probe(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}

	if p.Tags["title"] != "Synthetic Tone" {
		t.Errorf("title lost: %v", p.Tags)
	}
	for k := range p.Tags {
		if strings.HasPrefix(k, "id3v2_priv.") {
			t.Errorf("binary tag kept: %s = %q", k, p.Tags[k])
		}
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

// TestMerge: the keep list is ordered, joined where parts touch or
// overlap, in milliseconds, and cut to the track.
func TestMerge(t *testing.T) {
	cases := []struct {
		name     string
		in       []Range
		duration float64
		want     []Range
	}{
		{"empty", nil, 100, nil},
		{"ordered", []Range{{30, 40}, {0, 10}}, 0, []Range{{0, 10}, {30, 40}}},
		{"adjacent", []Range{{0, 10}, {10, 20}, {25, 30}}, 0, []Range{{0, 20}, {25, 30}}},
		{"overlapping", []Range{{0, 12}, {10, 20}, {11, 15}}, 0, []Range{{0, 20}}},
		{"clamped", []Range{{-2, 5}, {90, 130}, {120, 140}}, 100, []Range{{0, 5}, {90, 100}}},
		{"empty parts", []Range{{5, 5}, {9, 3}, {7, 8}}, 0, []Range{{7, 8}}},
		{"milliseconds", []Range{{0.00049, 1.23456}}, 0, []Range{{0, 1.235}}},
	}

	for _, c := range cases {
		if got := Merge(c.in, c.duration); !slices.Equal(got, c.want) {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}

	if got := Total([]Range{{0, 10}, {30, 42.5}}); got != 22.5 {
		t.Errorf("Total = %v", got)
	}
}

// TestKeep: without a budget every segment is kept; with one the best
// ranked first, the last cut to fit when enough is left, in time order.
func TestKeep(t *testing.T) {
	// verse 0-40 (rank 2), chorus 60-90 (rank 1), bridge 120-150 (rank 3), outro 200-204 (rank 4)
	segments := []models.CutSegment{
		{Start: 0, End: 40, Rank: 2},
		{Start: 60, End: 90, Rank: 1},
		{Start: 120, End: 150, Rank: 3},
		{Start: 200, End: 204, Rank: 4},
	}

	cases := []struct {
		name   string
		budget float64
		want   []Range
	}{
		{"no budget", 0, []Range{{0, 40}, {60, 90}, {120, 150}, {200, 204}}},
		{"everything fits", 500, []Range{{0, 40}, {60, 90}, {120, 150}, {200, 204}}},
		{"two fit exactly", 70, []Range{{0, 40}, {60, 90}}},
		{"the third is cut", 80, []Range{{0, 40}, {60, 90}, {120, 130}}},
		{"too little left for the third", 74, []Range{{0, 40}, {60, 90}}},
		{"the second is cut", 45, []Range{{0, 15}, {60, 90}}},
		{"shorter than the best", 20, []Range{{60, 80}}},
		{"shorter than a piece", 3, []Range{{60, 63}}},
	}

	for _, c := range cases {
		got := Keep(segments, c.budget)
		if !slices.Equal(got, c.want) {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
		if c.budget > 0 && Total(got) > c.budget {
			t.Errorf("%s: %v s over the budget", c.name, Total(got))
		}
	}

	// the order of the list does not matter, the ranks do; neighbours are joined
	if got := Keep([]models.CutSegment{{Start: 30, End: 60, Rank: 1}, {Start: 0, End: 30, Rank: 2}}, 0); !slices.Equal(got, []Range{{0, 60}}) {
		t.Errorf("joined: %v", got)
	}
	if Keep(nil, 30) != nil {
		t.Error("no segments, no parts")
	}
}

// TestKeepName: every distinct keep list has its own file, the same list
// the same file however it is written.
func TestKeepName(t *testing.T) {
	spec := func(keep ...Range) Spec { return Spec{Codec: "wav", SampleRate: 48000, Channels: 1, Keep: keep} }

	a := spec(Range{0, 30}, Range{60, 90}).Name()
	if !strings.HasPrefix(a, "audio_48000_mono_condensed_60s_") || !strings.HasSuffix(a, ".wav") || len(a) != len("audio_48000_mono_condensed_60s_")+8+len(".wav") {
		t.Fatalf("name = %q", a)
	}

	seen := map[string]string{a: "first"}
	for label, s := range map[string]Spec{
		"same length, other parts": spec(Range{0, 30}, Range{61, 91}),
		"one part":                 spec(Range{0, 60}),
		"a millisecond":            spec(Range{0, 30}, Range{60, 90.001}),
		"other rate":               {Codec: "wav", SampleRate: 16000, Channels: 1, Keep: []Range{{0, 30}, {60, 90}}},
		"a stem":                   {Codec: "wav", SampleRate: 48000, Channels: 1, Label: "vocals", Keep: []Range{{0, 30}, {60, 90}}},
		"no keep list":             WAV48Mono,
	} {
		name := s.Name()
		if other, ok := seen[name]; ok {
			t.Errorf("%s and %s share the file %s", label, other, name)
		}
		seen[name] = label
	}

	// written in another order or in two touching parts: the same parts
	if b := spec(Range{60, 90}, Range{0, 10}, Range{10, 30}).Name(); b != a {
		t.Errorf("the same parts: %s and %s", a, b)
	}
}

// TestPreparerArgsKeep: a keep list is one ffmpeg run with a filter graph
// of numbers only; the source stays an argument.
func TestPreparerArgsKeep(t *testing.T) {
	p := &Preparer{Probe: &Probe{Duration: 200}}
	src := "/tmp/reporter/job-1/orig; rm -rf $HOME `x`.flac"
	dst := "/tmp/reporter/job-1/prepared/x.wav"

	args, err := p.Args(Spec{Codec: "wav", SampleRate: 16000, Channels: 1, Keep: []Range{{60, 90.5}, {0, 30}, {180, 200}}}, src, dst)
	if err != nil {
		t.Fatal(err)
	}

	graph := "[0:a:0]asplit=3[s0][s1][s2];" +
		"[s0]atrim=start=0.000:end=30.000,asetpts=PTS-STARTPTS,afade=t=out:st=29.985:d=0.015[p0];" +
		"[s1]atrim=start=60.000:end=90.500,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.015,afade=t=out:st=30.485:d=0.015[p1];" +
		"[s2]atrim=start=180.000:end=200.000,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.015[p2];" +
		"[p0][p1][p2]concat=n=3:v=0:a=1[out]"

	want := []string{"-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
		"-i", src, "-filter_complex", graph,
		"-map", "[out]", "-vn", "-sn", "-dn", "-map_metadata", "-1",
		"-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", "-y", dst}
	if !slices.Equal(args, want) {
		t.Errorf("args =\n%q\nwant\n%q", args, want)
	}

	// one part needs no split and no concat; without a probe the end of the track is unknown
	one, err := (&Preparer{}).Args(Spec{Codec: "mp3", Keep: []Range{{10, 20}}}, src, dst)
	if err != nil || !slices.Contains(one, "[0:a:0]atrim=start=10.000:end=20.000,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.015,afade=t=out:st=9.985:d=0.015[out]") {
		t.Errorf("one part: %q %v", one, err)
	}

	// a part shorter than two fades
	short, _ := p.Args(Spec{Codec: "wav", Keep: []Range{{10, 10.02}}}, src, dst)
	if !slices.Contains(short, "[0:a:0]atrim=start=10.000:end=10.020,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.010,afade=t=out:st=0.010:d=0.010[out]") {
		t.Errorf("short part: %q", short)
	}

	for _, a := range args {
		if a == "sh" || a == "-c" || strings.Contains(a, "loudnorm") || (a != src && strings.Contains(a, "rm -rf")) {
			t.Errorf("unsafe or normalizing argument %q", a)
		}
	}

	// a window and a keep list are two different cuts
	if _, err := p.Args(Spec{Codec: "wav", Start: 5, Keep: []Range{{10, 20}}}, src, dst); err == nil {
		t.Error("a keep list with a start accepted")
	}
}

// TestFileSource: times of a condensed file are mapped to the track
// through its parts, times of a window by its start.
func TestFileSource(t *testing.T) {
	// 0-30 of the file is 10-40 of the track, 30-50 is 100-120, 50-60 is 200-210
	f := &File{Duration: 60, Keep: []Range{{10, 40}, {100, 120}, {200, 210}}}

	for at, want := range map[float64]float64{0: 10, 12.5: 22.5, 29.999: 39.999, 30: 100, 45: 115, 50: 200, 59: 209, 60: 210, 75: 210, -1: 10} {
		if got := f.Source(at); got != want {
			t.Errorf("Source(%v) = %v, want %v", at, got, want)
		}
	}

	spans := []struct {
		start, end float64
		want       []Range
	}{
		{0, 30, []Range{{10, 40}}},
		{5, 10, []Range{{15, 20}}},
		{30, 50, []Range{{100, 120}}},
		{25, 35, []Range{{35, 40}, {100, 105}}},
		{20, 60, []Range{{30, 40}, {100, 120}, {200, 210}}},
		{29.9995, 40, []Range{{100, 110}}},
		{55, 90, []Range{{205, 210}}},
		{70, 90, nil},
		{10, 10, nil},
	}
	for _, c := range spans {
		got := f.Parts(c.start, c.end)
		if !slices.Equal(got, c.want) {
			t.Errorf("Parts(%v, %v) = %v, want %v", c.start, c.end, got, c.want)
		}

		span, ok := f.Span(c.start, c.end)
		if ok != (len(c.want) == 1) || (ok && span != c.want[0]) {
			t.Errorf("Span(%v, %v) = %v %v", c.start, c.end, span, ok)
		}
	}

	if got := f.Analyzed("full"); !slices.Equal(got, []models.AnalyzedSegment{{Start: 10, End: 40, Label: "condensed"}, {Start: 100, End: 120, Label: "condensed"}, {Start: 200, End: 210, Label: "condensed"}}) || !f.Condensed() {
		t.Errorf("Analyzed = %v", got)
	}

	// a window of the track
	w := &File{Duration: 30, Spec: Spec{Start: 60, Duration: 30}}
	if w.Condensed() || w.Source(12) != 72 || !slices.Equal(w.Parts(5, 10), []Range{{65, 70}}) || !slices.Equal(w.Analyzed("window"), []models.AnalyzedSegment{{Start: 60, End: 90, Label: "window"}}) {
		t.Errorf("window: %v %v %v", w.Source(12), w.Parts(5, 10), w.Analyzed("window"))
	}

	var none *File
	if none.Condensed() {
		t.Error("no file is not condensed")
	}
}

// TestPreparerKeep cuts a generated signal with ffmpeg: the file is as
// long as its parts, made once, and a stem is cut the same way.
func TestPreparerKeep(t *testing.T) {
	src := lavfi(t, "tone.flac", "-f", "lavfi", "-i", "sine=frequency=440:duration=20", "-ac", "2", "-c:a", "flac")
	stem := lavfi(t, "vocals.wav", "-f", "lavfi", "-i", "sine=frequency=880:duration=20", "-c:a", "pcm_s16le")
	bin, runs := counting(t)
	tools := &Tools{FFmpeg: "ffmpeg", FFprobe: "ffprobe"}

	prep := &Preparer{Tools: &Tools{FFmpeg: bin}, Original: src, Probe: &Probe{Duration: 20, Channels: 2, SampleRate: 44100}, Dir: t.TempDir(), Context: context.Background()}
	ctx := context.Background()

	// out of order, overlapping and past the end: 2-5, 8-12.5, 15-20
	keep := []Range{{15, 30}, {2, 5}, {8, 11}, {10, 12.5}}
	spec := Spec{Codec: "wav", SampleRate: 16000, Channels: 1, Keep: keep}

	f, err := prep.Get(ctx, spec)
	if err != nil {
		t.Fatal(err)
	}

	want := []Range{{2, 5}, {8, 12.5}, {15, 20}}
	if !slices.Equal(f.Keep, want) || f.Duration != 12.5 || !f.Condensed() || filepath.Base(f.Path) != f.Spec.Name() || f.Size == 0 {
		t.Fatalf("file = %+v", f)
	}

	p, err := tools.Probe(ctx, f.Path)
	if err != nil || math.Abs(p.Duration-12.5) > 0.05 || p.SampleRate != 16000 || p.Channels != 1 || p.Codec != "pcm_s16le" {
		t.Fatalf("probe = %+v %v", p, err)
	}

	// the same parts again: the same file, no second run
	again, err := prep.Get(ctx, Spec{Codec: "wav", SampleRate: 16000, Channels: 1, Keep: want})
	if err != nil || again.Path != f.Path {
		t.Fatalf("again = %+v %v", again, err)
	}
	if n := runs(); n != 1 {
		t.Errorf("ffmpeg ran %d times for one keep list", n)
	}

	// one part, as mp3
	one, err := prep.Get(ctx, Spec{Codec: "mp3", Channels: 1, Bitrate: 96, Keep: []Range{{4, 10}}})
	if err != nil {
		t.Fatal(err)
	}
	if p, err := tools.Probe(ctx, one.Path); err != nil || math.Abs(p.Duration-6) > 0.15 || one.Duration != 6 {
		t.Fatalf("one part: %+v %v", p, err)
	}

	// a stem of the job is cut by the same list
	s := spec
	s.Source, s.Label = stem, "vocals"
	v, err := prep.Get(ctx, s)
	if err != nil || v.Path == f.Path || !strings.HasPrefix(filepath.Base(v.Path), "vocals_16000_mono_condensed_12.5s_") {
		t.Fatalf("stem = %+v %v", v, err)
	}
	if p, err := tools.Probe(ctx, v.Path); err != nil || math.Abs(p.Duration-12.5) > 0.05 {
		t.Fatalf("stem probe = %+v %v", p, err)
	}

	// nothing of the list is inside the track
	if _, err := prep.Get(ctx, Spec{Codec: "wav", Keep: []Range{{25, 30}}}); code(err) != models.CodeConversionFailed {
		t.Errorf("outside the track: %v", err)
	}

	// the whole track is still the whole track
	full, err := prep.Get(ctx, WAV16Mono)
	if err != nil || full.Condensed() || full.Duration != 20 {
		t.Fatalf("full = %+v %v", full, err)
	}
}

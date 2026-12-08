// Package audio reads the original with ffprobe, measures it with ffmpeg
// and prepares the derived files the providers ask for. ffmpeg and
// ffprobe always run with exec.CommandContext and an argument list,
// never a shell, and may open local files only (-protocol_whitelist
// file). The original file is never changed.
package audio

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/angels-you/air/models"
)

// Tools are the ffmpeg binaries.
type Tools struct {
	FFmpeg  string
	FFprobe string
}

// Probe is the file as ffprobe reads it: the container is detected from
// the content, never from the extension or the declared mime.
type Probe struct {
	Format        string // mp3, wav, flac, aac, m4a, ogg, opus, aiff, wma, mp4
	Ext           string
	MIME          string
	Codec         string
	SampleFmt     string
	BitDepth      int // 0: unknown or lossy
	Duration      float64
	Bitrate       int64
	SampleRate    int
	Channels      int
	ChannelLayout string
	HasVideo      bool // a real video stream, not a cover
	Artwork       *models.Artwork
	Tags          map[string]string
}

// probeOutput is the part of ffprobe json AIR reads.
type probeOutput struct {
	Streams []struct {
		CodecType        string            `json:"codec_type"`
		CodecName        string            `json:"codec_name"`
		SampleFmt        string            `json:"sample_fmt"`
		SampleRate       string            `json:"sample_rate"`
		Channels         int               `json:"channels"`
		ChannelLayout    string            `json:"channel_layout"`
		BitRate          string            `json:"bit_rate"`
		Duration         string            `json:"duration"`
		BitsPerRawSample string            `json:"bits_per_raw_sample"`
		BitsPerSample    int               `json:"bits_per_sample"`
		Width            int               `json:"width"`
		Height           int               `json:"height"`
		Tags             map[string]string `json:"tags"`
		Disposition      struct {
			AttachedPic int `json:"attached_pic"`
		} `json:"disposition"`
	} `json:"streams"`
	Format struct {
		FormatName string            `json:"format_name"`
		Duration   string            `json:"duration"`
		BitRate    string            `json:"bit_rate"`
		Tags       map[string]string `json:"tags"`
	} `json:"format"`
}

// Check runs both tools once: a missing binary is a start failure.
func (a *Tools) Check(ctx context.Context) error {
	for _, bin := range []string{a.FFmpeg, a.FFprobe} {
		err := exec.CommandContext(ctx, bin, "-hide_banner", "-version").Run()
		if err != nil {
			return fmt.Errorf("audio: %s: %w", bin, err)
		}
	}

	return nil
}

// Ready is Check (readiness probe).
func (a *Tools) Ready(ctx context.Context) error {
	return a.Check(ctx)
}

// Probe reads path.
func (a *Tools) Probe(ctx context.Context, path string) (*Probe, error) {
	args := []string{
		"-v", "error",
		"-protocol_whitelist", "file",
		"-print_format", "json",
		"-show_format",
		"-show_streams",
		path,
	}

	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, a.FFprobe, args...)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	err := cmd.Run()
	if err != nil {
		if ctx.Err() != nil {
			return nil, models.NewError(models.CodeTimeout, "ffprobe stopped", true, ctx.Err())
		}

		return nil, models.NewError(models.CodeInvalidAudio, "ffprobe cannot read the file", false, fmt.Errorf("%w: %s", err, Tail(stderr.String())))
	}

	return ParseProbe(stdout.Bytes())
}

// ParseProbe maps ffprobe json.
func ParseProbe(data []byte) (*Probe, error) {
	var out probeOutput

	err := json.Unmarshal(data, &out)
	if err != nil {
		return nil, models.NewError(models.CodeInvalidAudio, "ffprobe output is not valid", false, err)
	}

	p := &Probe{Tags: map[string]string{}}
	audio := -1
	for i, s := range out.Streams {
		switch {
		case s.CodecType == "audio" && audio < 0:
			audio = i
		case s.CodecType == "video" && s.Disposition.AttachedPic == 1:
			p.Artwork = &models.Artwork{Present: true, Codec: s.CodecName, Width: positive(s.Width), Height: positive(s.Height)}
		case s.CodecType == "video":
			p.HasVideo = true
		}
	}

	if audio < 0 {
		return nil, models.NewError(models.CodeInvalidAudio, "the file has no audio stream", false, nil)
	}
	s := out.Streams[audio]

	p.Codec = s.CodecName
	p.SampleFmt = s.SampleFmt
	p.Channels = s.Channels
	p.ChannelLayout = s.ChannelLayout
	p.SampleRate = atoi(s.SampleRate)

	p.Duration = atof(out.Format.Duration)
	if p.Duration <= 0 {
		p.Duration = atof(s.Duration)
	}

	p.Bitrate = int64(atoi(out.Format.BitRate))
	if p.Bitrate <= 0 {
		p.Bitrate = int64(atoi(s.BitRate))
	}

	// bit depth only means something for lossless codecs
	if p.Lossless() {
		p.BitDepth = atoi(s.BitsPerRawSample)
		if p.BitDepth == 0 {
			p.BitDepth = s.BitsPerSample
		}
	}

	// tags: the container first, the stream fills the gaps; binary ones are left out
	for k, v := range out.Format.Tags {
		k = strings.ToLower(k)
		if Text(k, v) {
			p.Tags[k] = v
		}
	}
	for k, v := range s.Tags {
		k = strings.ToLower(k)
		if _, ok := p.Tags[k]; !ok && Text(k, v) {
			p.Tags[k] = v
		}
	}

	err = p.container(out.Format.FormatName)
	if err != nil {
		return nil, err
	}

	switch {
	case p.Duration <= 0:
		return nil, models.NewError(models.CodeInvalidAudio, "the audio has no duration", false, nil)
	case p.SampleRate <= 0:
		return nil, models.NewError(models.CodeInvalidAudio, "the audio has no sample rate", false, nil)
	case p.Channels <= 0:
		return nil, models.NewError(models.CodeInvalidAudio, "the audio has no channels", false, nil)
	}

	return p, nil
}

// escaped is a byte ffprobe could not print, written as \xNN.
var escaped = regexp.MustCompile(`\\x[0-9a-fA-F]{2}`)

// Text reports a tag a person can read. Left out: the private frames of
// other programs (id3v2_priv.traktor4, id3v2_priv.http://www.cdtag.com:
// binary data ffprobe prints as \xNN escapes), any other value with two
// or more such escapes, invalid UTF-8, control characters other than
// tab and new line, and empty values.
func Text(key, value string) bool {
	if strings.HasPrefix(key, "id3v2_priv.") || strings.TrimSpace(value) == "" || !utf8.ValidString(value) {
		return false
	}

	for _, r := range value {
		if unicode.IsControl(r) && r != '\t' && r != '\n' && r != '\r' {
			return false
		}
	}

	return len(escaped.FindAllStringIndex(value, 2)) < 2
}

// container sets Format, Ext and MIME from the ffprobe format list and
// the codec.
func (a *Probe) container(name string) error {
	formats := strings.Split(name, ",")
	has := func(f string) bool {
		for _, x := range formats {
			if x == f {
				return true
			}
		}

		return false
	}

	switch {
	case has("mp3"):
		a.set("mp3", "mp3", "audio/mpeg")
	case has("wav"):
		a.set("wav", "wav", "audio/wav")
	case has("flac"):
		a.set("flac", "flac", "audio/flac")
	case has("aac"):
		a.set("aac", "aac", "audio/aac")
	case has("aiff"):
		a.set("aiff", "aiff", "audio/aiff")
	case has("asf"):
		a.set("wma", "wma", "audio/x-ms-wma")
	case has("ogg") && a.Codec == "opus":
		a.set("opus", "opus", "audio/ogg")
	case has("ogg"):
		a.set("ogg", "ogg", "audio/ogg")
	case has("mov") || has("mp4") || has("m4a"):
		if a.HasVideo {
			a.set("mp4", "mp4", "video/mp4")
		} else {
			a.set("m4a", "m4a", "audio/mp4")
		}
	case has("matroska") || has("webm"):
		a.set("webm", "webm", "audio/webm")
	default:
		return models.NewError(models.CodeUnsupportedFormat, "container "+name+" is not supported", false, nil)
	}

	return nil
}

// set fills the container fields.
func (a *Probe) set(format, ext, mime string) {
	a.Format = format
	a.Ext = ext
	a.MIME = mime
}

// Lossless reports a codec that keeps every sample.
func (a *Probe) Lossless() bool {
	switch {
	case a.Codec == "flac", a.Codec == "alac", a.Codec == "wavpack", a.Codec == "ape", a.Codec == "tta", a.Codec == "wmalossless":
		return true
	case strings.HasPrefix(a.Codec, "pcm_"):
		return true
	}

	return false
}

// Tail is the last 300 bytes of a tool output.
func Tail(s string) string {
	s = strings.TrimSpace(s)
	if len(s) > 300 {
		s = s[len(s)-300:]
	}

	return s
}

// positive is v as a pointer when positive.
func positive(v int) *int {
	if v <= 0 {
		return nil
	}

	return &v
}

// atoi is the integer of s, 0 when not one.
func atoi(s string) int {
	n, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		return 0
	}

	return n
}

// atof is the number of s, 0 when not one.
func atof(s string) float64 {
	n, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil {
		return 0
	}

	return n
}

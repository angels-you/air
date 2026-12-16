package local

import (
	"context"
	"errors"
	"maps"
	"net/http"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/runpod"
	"github.com/angels-you/air/models"
	clap "github.com/angels-you/air/services/clap/client"
)

type bundleAdapter struct {
	clapAdapter
	queue *runpod.Queue
}

// NewBundle registers a separate paid provider with one queue shared by all jobs.
func NewBundle(cfg CLAPConfig) *Service {
	return (&bundleAdapter{clapAdapter: clapAdapter{cfg: cfg}}).service(nil)
}

// service shares the prompt settings with CLAP but uses a dedicated endpoint.
func (a *bundleAdapter) service(transport http.RoundTripper) *Service {
	config, err := a.cfg.Runpod.BundleConfig()
	a.setupErr = err
	if err == nil {
		a.remote, a.setupErr = runpod.New(config, transport)
	}
	a.queue = runpod.NewQueue(config.BundleWait)
	return &Service{
		name: models.RunpodBundle, verified: true, remote: &config,
		cfg:  ServiceConfig{Enabled: a.cfg.Runpod.BundleEndpoint != "", Device: "runpod", Model: runpod.BundleVersion},
		spec: audio.Spec{Codec: "mp3", Bitrate: 192, SampleRate: 44100, Channels: 2},
		caps: []models.Capability{models.CapabilityGenre, models.CapabilityMood, models.CapabilityInstruments,
			models.CapabilityVocals, models.CapabilityAudioEmbedding, models.CapabilityStructure,
			models.CapabilityTempo, models.CapabilitySeparation, models.CapabilityLyrics},
		run: a.analyze, skips: []string{models.CodeTooShort},
	}
}

// analyze prepares one full-length stereo upload, including all six dictionaries.
func (a *bundleAdapter) analyze(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
	if a.setupErr != nil {
		return nil, a.setupErr
	}
	if f.Duration > 600 {
		return nil, Failure(413, "too_long", "bundle accepts up to 600 seconds")
	}
	if f.Duration > 0 && f.Duration < 5 {
		return nil, Failure(422, "too_short", "bundle needs five seconds")
	}
	a.once.Do(a.load)
	if len(a.missing) > 0 {
		return nil, errors.New("missing CLAP bundle dictionaries")
	}
	opt := clap.Options{SegmentSeconds: a.cfg.SegmentSeconds, SegmentOverlap: &a.cfg.SegmentOverlap,
		IncludeSegments: a.cfg.ReturnSegments && req.Options.AudioEmbeddings, Top: a.cfg.Top, Dictionaries: a.dicts}
	if err := a.queue.Enter(ctx); err != nil {
		return nil, err
	}
	defer a.queue.Leave()
	result, err := a.remote.AnalyzeBundle(ctx, f.Path, opt, a.cfg.Model, a.cfg.Checkpoint)
	if err != nil {
		return nil, clapFailure(err)
	}
	return a.output(result, req.Options), nil
}

// output reuses the three existing decoders and exposes Demucs energy without stem files.
func (a *bundleAdapter) output(r *runpod.Bundle, opt models.Options) *Output {
	out := clapOutput(&r.CLAP, opt.AudioEmbeddings)
	out.Model, out.Version = runpod.BundleVersion, r.CLAP.Revision
	out.AudioSeconds, out.ElapsedMS = &r.Duration, r.ElapsedMS
	out.Data["accelerator"] = r.Info.Accelerator
	out.Data["timings_ms"] = r.Timings
	out.Features["peak_device_mib"] = r.PeakMiB
	for name, v := range r.Demucs.Energy {
		if v != nil {
			out.Features[name+"_energy_ratio"] = *v
		}
	}
	if opt.Structure {
		a.merge(out, allInOneOutput(&r.AllInOne))
	} else {
		allInOneBeats(out, &r.AllInOne)
	}
	if opt.Lyrics {
		speech := whisperOutput(&r.Whisper, WhisperConfig{})
		a.merge(out, speech)
		out.LyricsModel = r.Info.Whisper
	}
	return out
}

// merge keeps model warnings and decoded features under the single billed provider.
func (a *bundleAdapter) merge(out, part *Output) {
	maps.Copy(out.Features, part.Features)
	maps.Copy(out.Data, part.Data)
	out.Warnings = append(out.Warnings, part.Warnings...)
	out.Partial = out.Partial || part.Partial
}

package local

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/url"
	"os"
	"path/filepath"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	demucs "github.com/angels-you/air/services/demucs/client"
)

// demucsStems are the files the adapter must end with: the four sources
// and the instrumental (drums + bass + other).
var demucsStems = []string{"vocals", "drums", "bass", "other", "instrumental"}

// NewDemucs is the demucs service (services/demucs): the track separated
// into vocals, drums, bass and other. The stems are unpacked as 16 bit
// wav into the stems folder of the job (whisper reads the vocals stem)
// and are deleted with the job folder; the relative energy of the stems
// and the vocal presence are measured by the service.
func NewDemucs(cfg ServiceConfig) *Service {
	c := demucs.New(cfg.URL)
	c.Token = cfg.APIKey

	return &Service{
		name: "demucs", cfg: cfg, verified: true,
		caps: []models.Capability{models.CapabilitySeparation, models.CapabilityVocals},
		spec: audio.WAV44Stereo,
		ping: func(ctx context.Context) error {
			info, err := c.Ready(ctx)
			if err != nil {
				return err
			}

			// the model is chosen by the container: a different one is a wrong setup
			if cfg.Model != "" && info.Model != cfg.Model {
				return fmt.Errorf("service runs model %s, DEMUCS_MODEL is %s", info.Model, cfg.Model)
			}

			return nil
		},
		run: func(ctx context.Context, req *providers.Request, f *audio.File) (*Output, error) {
			dir := filepath.Join(req.Dir, "stems")

			res, err := c.Separate(ctx, f.Path, dir, demucs.Options{
				Format:       "wav",
				Bits:         16,
				MaxStemBytes: demucsStemLimit(f.Duration),
			})
			if err != nil {
				return nil, demucsFailure(ctx, err)
			}

			out, err := demucsOutput(res)
			if err != nil {
				// an incomplete separation is not kept
				for _, p := range res.Files {
					os.Remove(p)
				}

				return nil, err
			}

			return out, nil
		},
	}
}

// demucsStemLimit caps one unpacked stem: 16 bit stereo at 44.1 kHz of
// the sent duration plus a second and the wav header.
func demucsStemLimit(seconds float64) int64 {
	if seconds <= 0 {
		return 0 // the default of the client
	}

	return int64(math.Ceil(seconds+1))*44100*2*2 + 1<<16
}

// demucsFailure maps an error of the client to a provider error.
func demucsFailure(ctx context.Context, err error) error {
	var api *demucs.APIError
	if errors.As(err, &api) {
		if api.Code == "too_long" || api.Code == "too_large" {
			return models.NewError(models.CodeTooLong, providers.Cut(api.Message, 200), false, nil)
		}

		return Failure(api.Status, api.Code, api.Message)
	}

	if ctx.Err() != nil {
		return ctx.Err()
	}

	// no http answer: the transport failed
	var uerr *url.Error
	if errors.As(err, &uerr) {
		return Failure(0, "", err.Error())
	}

	// the archive is not what the service promises, or the disk failed
	return models.NewError(models.CodeBadResponse, providers.Cut(err.Error(), 200), false, err)
}

// demucsOutput maps a separation of the service to the provider output.
// Unknown feature values (null in the manifest: a silent stem has no
// level, a silent track no energy shares) stay absent.
func demucsOutput(res *demucs.Result) (*Output, error) {
	out := &Output{
		Model:     res.Model,
		Version:   res.Version,
		ElapsedMS: int64(math.Round(res.ProcessingSeconds * 1000)),
		Features:  map[string]any{},
		Artifacts: map[string]string{},
	}

	if res.DurationSeconds > 0 {
		seconds := res.DurationSeconds
		out.AudioSeconds = &seconds
	}

	for _, name := range demucsStems {
		p := res.Files[name]
		if p == "" {
			return nil, models.NewError(models.CodeBadResponse, "demucs service did not return the "+name+" stem", false, nil)
		}

		out.Artifacts[name] = p
	}

	for k, v := range res.Features {
		switch x := v.(type) {
		case float64:
			if math.IsNaN(x) || math.IsInf(x, 0) {
				continue
			}
			out.Features[k] = x
		case bool:
			out.Features[k] = x
		}
	}

	// the shares are the reason to run: without them the answer is broken
	if _, ok := out.Features["vocal_presence"]; !ok {
		return nil, models.NewError(models.CodeBadResponse, "demucs service returned no vocal presence", false, nil)
	}

	settings := map[string]any{
		"shifts":        res.Shifts,
		"overlap":       res.Overlap,
		"block_seconds": res.BlockSeconds,
		"device":        res.Device,
		"torch":         res.Torch,
	}
	if res.Segment != nil {
		settings["segment_seconds"] = *res.Segment
	}

	out.Data = map[string]any{
		"sources":     demucsStems,
		"sample_rate": res.SampleRate,
		"channels":    res.Channels,
		"bits":        res.Bits,
		"gain":        res.Gain,
		"settings":    settings,
	}
	for _, k := range []string{"vocal_segments", "vocal_segments_truncated", "thresholds"} {
		if v, ok := res.Data[k]; ok && v != nil {
			out.Data[k] = v
		}
	}

	if res.Gain > 0 && res.Gain < 1 {
		out.Warnings = append(out.Warnings, fmt.Sprintf("stems attenuated by %.2f dB to avoid clipping", -20*math.Log10(res.Gain)))
	}

	return out, nil
}

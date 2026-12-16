package runpod

import (
	"context"
	"errors"
	"math"
	"os"
	"time"

	allinone "github.com/angels-you/air/services/allinone/client"
	clap "github.com/angels-you/air/services/clap/client"
	whisper "github.com/angels-you/air/services/whisper/client"
)

const BundleVersion = "air-four-v2"

// BundleConfig selects the independent endpoint without modifying CLAP.
func (a Config) BundleConfig() (Config, error) {
	if !endpointID.MatchString(a.BundleEndpoint) || a.Endpoint == a.BundleEndpoint {
		return Config{}, errors.New("RUNPOD_BUNDLE_ENDPOINT must be a separate endpoint ID")
	}
	if a.BundleWait < 0 || a.BundleWait >= a.Timeout {
		return Config{}, errors.New("RUNPOD_BUNDLE_WAIT must be nonnegative and shorter than RUNPOD_TIMEOUT")
	}
	a.Endpoint = a.BundleEndpoint
	return a, a.Check()
}

// Bundle is one billable result with no downloadable stems.
type Bundle struct {
	Info struct {
		clap.Info
		Accelerator string `json:"accelerator"`
		AllInOne    string `json:"allinone"`
		Whisper     string `json:"whisper"`
	} `json:"info"`
	CLAP   clap.Result `json:"clap"`
	Demucs struct {
		Model  string              `json:"model"`
		Energy map[string]*float64 `json:"energy_share"`
	} `json:"demucs"`
	AllInOne  allinone.Result  `json:"allinone"`
	Whisper   whisper.Result   `json:"whisper"`
	Duration  float64          `json:"duration"`
	ElapsedMS int64            `json:"elapsed_ms"`
	Timings   map[string]int64 `json:"timings_ms"`
	PeakMiB   int              `json:"peak_device_mib"`
}

// Queue serializes uploads across AIR jobs and collects arrivals before a cold start.
type Queue struct {
	slot chan struct{}
	wait time.Duration
	last time.Time
}

// NewQueue creates one lane per endpoint for the lifetime of a reporter.
func NewQueue(wait time.Duration) *Queue {
	return &Queue{slot: make(chan struct{}, 1), wait: wait}
}

// Enter waits for the previous upload without opening a second GPU connection.
func (a *Queue) Enter(ctx context.Context) error {
	select {
	case a.slot <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	}
	if a.wait > 0 && time.Since(a.last) >= 8*time.Second {
		select {
		case <-time.After(a.wait):
		case <-ctx.Done():
			<-a.slot
			return ctx.Err()
		}
	}
	if err := ctx.Err(); err != nil {
		<-a.slot
		return err
	}
	return nil
}

// Leave immediately admits the next track while the worker is warm.
func (a *Queue) Leave() {
	a.last = time.Now()
	<-a.slot
}

// AnalyzeBundle validates the combined worker before the only paid upload.
func (a *Client) AnalyzeBundle(ctx context.Context, path string, opt clap.Options, model, revision string) (*Bundle, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	stat, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if stat.Size() <= 0 || stat.Size() > MaxAudioBytes {
		return nil, &clap.Error{Status: 413, Code: "too_long", Message: "invalid bundle audio size"}
	}
	// The larger image can take several minutes to start on a new host.
	info, err := a.probe(ctx, 15)
	if err != nil {
		return nil, a.failure(ctx, err)
	}
	if info.Bundle != BundleVersion || !a.matches(info, model, revision) {
		return nil, errors.New("Runpod bundle model, version or device mismatch")
	}
	var result Bundle
	if err = a.clap.AnalyzeInto(ctx, f, stat.Size(), "audio.mp3", opt, &result); err != nil {
		return nil, a.failure(ctx, err)
	}
	if result.Info.Bundle != BundleVersion || !a.matches(&result.Info.Info, info.Model, info.Revision) ||
		!a.matches(&result.CLAP.Info, info.Model, info.Revision) || !result.valid() {
		return nil, errors.New("invalid Runpod bundle result")
	}
	return &result, nil
}

// valid checks every model before admitting a response to the paid result cache.
func (a *Bundle) valid() bool {
	if a.Duration <= 0 || a.Duration > 600 || a.ElapsedMS <= 0 ||
		math.Abs(a.CLAP.DurationSeconds-a.Duration) > 0.2 || !a.CLAP.Normalized || clap.Valid(a.CLAP.Embedding, 512) != nil ||
		a.Info.AllInOne != "harmonix-all" || len(a.AllInOne.Segments) == 0 ||
		a.Info.Whisper != "small" || a.Whisper.Device != "cuda" || a.Whisper.Task != "transcribe" ||
		a.Demucs.Model != "htdemucs" || len(a.Demucs.Energy) != 4 {
		return false
	}
	for _, k := range []string{"vocals", "drums", "bass", "other"} {
		v, ok := a.Demucs.Energy[k]
		if !ok || v != nil && (*v < 0 || *v > 1) {
			return false
		}
	}
	return true
}

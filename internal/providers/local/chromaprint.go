package local

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// ChromaprintConfig are the CHROMAPRINT_* keys.
type ChromaprintConfig struct {
	Enabled bool          `env:"ENABLED"`
	Path    string        `env:"PATH"`
	Length  int           `env:"LENGTH"` // seconds fingerprinted, 0: the whole track
	Timeout time.Duration `env:"TIMEOUT"`
}

// Chromaprint makes an AcoustID compatible fingerprint with fpcalc. A
// fingerprint identifies a recording; it is not a similarity embedding.
type Chromaprint struct {
	cfg ChromaprintConfig

	once    sync.Once
	version string
	err     error
}

// NewChromaprint is the provider.
func NewChromaprint(cfg ChromaprintConfig) *Chromaprint {
	return &Chromaprint{cfg: cfg}
}

// Name of the provider.
func (a *Chromaprint) Name() string { return "chromaprint" }

// Version of the adapter.
func (a *Chromaprint) Version() string { return "1.0.0" }

// Enabled by CHROMAPRINT_ENABLED.
func (a *Chromaprint) Enabled() bool { return a.cfg.Enabled }

// Capabilities of the provider.
func (a *Chromaprint) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityFingerprint}
}

// Info of the provider.
func (a *Chromaprint) Info() providers.Info {
	return providers.Info{
		Kind:     models.KindLocal,
		Stage:    providers.StageAnalyze,
		Device:   "cpu",
		Verified: true,
		Free:     true,
		Audio:    []audio.Spec{audio.WAV44Stereo},
		Timeout:  a.cfg.Timeout,
	}
}

// Check finds fpcalc and reads its version once.
func (a *Chromaprint) Check() error {
	a.once.Do(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		out, err := exec.CommandContext(ctx, a.cfg.Path, "-version").CombinedOutput()
		if err != nil {
			a.err = models.NewError(models.CodeProviderUnavailable, "fpcalc is not available: "+a.cfg.Path, false, err)
			return
		}

		// "fpcalc version 1.5.1"
		f := strings.Fields(string(out))
		if len(f) > 0 {
			a.version = f[len(f)-1]
		}
	})

	return a.err
}

// Health is Check.
func (a *Chromaprint) Health(ctx context.Context) error {
	return a.Check()
}

// fpcalcOutput is fpcalc -json.
type fpcalcOutput struct {
	Duration    float64 `json:"duration"`
	Fingerprint string  `json:"fingerprint"`
}

// Analyze fingerprints the 44.1 kHz stereo wav (fpcalc decodes it
// without network access; the original container is not trusted to it).
func (a *Chromaprint) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	err := a.Check()
	if err != nil {
		return nil, err
	}

	f, err := req.Prep.Get(ctx, audio.WAV44Stereo)
	if err != nil {
		return nil, err
	}

	args := []string{"-json"}
	length := a.cfg.Length
	if length > 0 {
		args = append(args, "-length", strconv.Itoa(length))
	} else {
		args = append(args, "-length", "0")
	}
	args = append(args, f.Path)

	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, a.cfg.Path, args...)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	err = cmd.Run()
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}

		return nil, models.NewError(models.CodeProviderError, "fpcalc failed", false, fmt.Errorf("%w: %s", err, audio.Tail(stderr.String())))
	}

	var out fpcalcOutput
	err = json.Unmarshal(stdout.Bytes(), &out)
	if err != nil || out.Fingerprint == "" {
		return nil, models.NewError(models.CodeBadResponse, "fpcalc output has no fingerprint", false, errors.Join(err))
	}

	r := providers.NewResult(a, models.StatusComplete)
	r.Model = "chromaprint"
	r.Version = a.version

	analyzed := req.Duration()
	if length > 0 && float64(length) < analyzed {
		analyzed = float64(length)
	}
	r.AudioSeconds = providers.Seconds(analyzed)
	r.Segments = []models.AnalyzedSegment{{Start: 0, End: analyzed, Label: "fingerprint"}}

	r.Ensure().Fingerprints = []models.Fingerprint{{
		Provider:    "chromaprint",
		Algorithm:   "chromaprint",
		Version:     a.version,
		Duration:    providers.Seconds(out.Duration),
		Fingerprint: out.Fingerprint,
	}}

	return r, nil
}

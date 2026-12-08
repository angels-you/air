package local

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	librosa "github.com/angels-you/air/services/librosa/client"
)

// librosaAnswer is a real answer of the service (librosa 1.0.1, a 338 s
// track), trimmed: 8 of 461 beats, 4 points of every curve, some lists cut.
const librosaAnswer = `{
 "engine": "librosa", "version": "1.0.1", "elapsed_ms": 15993, "audio_seconds": 338.36, "sample_rate": 22050,
 "features": {
  "band_energy_high": 0.0187, "band_energy_low": 0.6555, "band_energy_mid": 0.3258,
  "beat_interval_mean": 0.7225, "beat_interval_std": 0.0161, "beat_regularity": 0.9778, "beat_strength": 5.8544, "beats_count": 461,
  "bpm": 83.05, "bpm_default": 112.35, "bpm_refined": true, "bpm_tempogram": 83.35,
  "chroma_mean": [0.279, 0.3502, 0.412, 0.2374, 0.3753, 0.2077, 0.4224, 0.5066, 0.3844, 0.4099, 0.2696, 0.5444],
  "crest_factor_db": 12.95, "harmonic_ratio": 0.7407,
  "key": "B", "key_confidence": 0.784, "key_margin": 0.126, "key_method": "krumhansl_schmuckler",
  "mfcc_mean": [-66.197, 87.691, 3.275, 30.093, 7.791, 5.824, 4.284, 1.688, -0.704, 3.89, -2.697, 2.206, 1.006, 4.812, 0.443, 3.37, -1.919, 2.741, 2.127, 4.418],
  "onset_count": 1437, "onset_rate": 4.247, "onset_strength_mean": 1.4809, "onset_strength_std": 1.7564,
  "percussive_onset_strength_mean": 2.1944, "percussive_ratio": 0.2593, "pulse_clarity": 0.7815,
  "rms_db_mean": -14.75, "rms_dynamic_range_db": 9.98, "rms_mean": 0.20438, "rms_std": 0.07714,
  "scale": "minor",
  "spectral_bandwidth_hz": 2574.33, "spectral_centroid_hz": 2279.74,
  "spectral_contrast_db": [16.949, 15.66, 18.769, 17.831, 17.529, 17.538, 17.124],
  "spectral_flatness": 0.0386, "spectral_rolloff_hz": 5060.42,
  "tempo_max": 85.78, "tempo_min": 80.4, "tempo_variation": 0.6,
  "tonnetz_mean": [0.136, -0.0787, 0.0858, -0.0213, -0.0078, -0.0244],
  "tuning_cents": 4, "zero_crossing_rate": 0.0879
 },
 "data": {
  "band_edges_hz": {"high": [4000, 11025], "low": [0, 250], "mid": [250, 4000]},
  "beats": [0.07, 0.766, 1.509, 2.252, 2.949, 3.669, 4.412, 5.132],
  "energy_curve": {"rms_db": [-21.12, -20.65, -21.27, -21.21], "window_seconds": 5.642},
  "frames": {"count": 14572, "hop_length": 512, "n_fft": 2048, "sample_rate": 22050},
  "onset_curve": {"strength": [2.0772, 1.9447, 1.8456, 1.7401], "window_seconds": 5.642},
  "tempo_candidates": [{"bpm": 83.35, "strength": 0.7815}, {"bpm": 161.5, "strength": 0.7536}, {"bpm": 112.35, "strength": 0.7337}],
  "tempo_curve": {"bpm": [83.03, 83.02, 82.97, 83.02], "max": 85.78, "mean": 83.05, "min": 80.4, "std": 0.6, "window_seconds": 5.642},
  "tonal_candidates": [{"correlation": 0.784, "scale": "minor", "tonic": "B"}, {"correlation": 0.658, "scale": "major", "tonic": "G"}]
 },
 "warnings": []
}`

// librosaSilence is the real answer for six seconds of silence, trimmed.
const librosaSilence = `{
 "engine": "librosa", "version": "1.0.1", "elapsed_ms": 162, "audio_seconds": 6, "sample_rate": 22050,
 "features": {"bpm": null, "bpm_default": null, "bpm_refined": null, "beats_count": null, "key": null, "scale": null, "key_confidence": null,
  "key_method": "krumhansl_schmuckler", "chroma_mean": null, "spectral_centroid_hz": null, "mfcc_mean": null, "rms_mean": 0, "rms_std": 0, "onset_rate": null},
 "data": {"beats": [], "tempo_candidates": [], "tonal_candidates": [],
  "tempo_curve": {"bpm": [], "max": null, "mean": null, "min": null, "std": null, "window_seconds": 4.992},
  "energy_curve": {"rms_db": [null], "window_seconds": 4.992}},
 "warnings": ["signal is silent: tempo and key are unknown"]
}`

// librosaResult decodes an answer the way the client does.
func librosaResult(t *testing.T, body string) *librosa.Result {
	t.Helper()

	var r librosa.Result
	if err := json.Unmarshal([]byte(body), &r); err != nil {
		t.Fatal(err)
	}

	return &r
}

// TestLibrosaOutput maps a real answer into the typed result.
func TestLibrosaOutput(t *testing.T) {
	out := librosaOutput(librosaResult(t, librosaAnswer))

	if out.Model != "librosa" || out.Version != "1.0.1" || out.ElapsedMS != 15993 || out.AudioSeconds == nil || *out.AudioSeconds != 338.36 || out.Partial || len(out.Warnings) != 0 {
		t.Fatalf("output = %+v", out)
	}

	// the names internal/aggregate reads
	f := out.Features
	for k, want := range map[string]any{
		"bpm": 83.05, "bpm_default": 112.35, "bpm_refined": true, "key": "B", "scale": "minor", "key_confidence": 0.784,
		"tempo_variation": 0.6, "onset_rate": 4.247, "beats_count": 461.0, "percussive_ratio": 0.2593, "harmonic_ratio": 0.7407,
		"spectral_centroid_hz": 2279.74, "spectral_bandwidth_hz": 2574.33, "spectral_rolloff_hz": 5060.42, "spectral_flatness": 0.0386,
		"tuning_cents": 4.0, "rms_dynamic_range_db": 9.98,
	} {
		if f[k] != want {
			t.Errorf("features[%s] = %v, want %v", k, f[k], want)
		}
	}

	if len(f["chroma_mean"].([]any)) != 12 || len(f["mfcc_mean"].([]any)) != 20 || len(f["spectral_contrast_db"].([]any)) != 7 || len(f["tonnetz_mean"].([]any)) != 6 {
		t.Errorf("lists = %v", f)
	}

	if _, ok := f["method"]; ok {
		t.Error("method would label the key provenance too")
	}

	// through parse: beats typed and shifted, the rest kept for the summary
	r := &models.ProviderResult{}
	parse(r, out, "librosa", "sha", 10)
	if len(r.Out.Beats) != 8 || r.Out.Beats[0] != 10.07 || r.Out.Beats[7] != 15.132 || r.Out.Tags != nil || len(r.Out.Embeddings) != 0 {
		t.Errorf("out = %+v", r.Out)
	}

	data := providers.Sanitize(dropLarge(out.Data))
	if _, ok := data["beats"]; ok {
		t.Error("beats stay inline")
	}

	tonal, _ := data["tonal_candidates"].([]any)
	tempo, _ := data["tempo_candidates"].([]any)
	curve, _ := data["tempo_curve"].(map[string]any)
	if len(tonal) != 2 || tonal[0].(map[string]any)["tonic"] != "B" || len(tempo) != 3 || curve["mean"] != 83.05 || len(curve["bpm"].([]any)) != 4 {
		t.Errorf("data = %v", data)
	}

	if _, err := json.Marshal(data); err != nil {
		t.Error(err)
	}
}

// TestLibrosaOutputUnknown leaves unknown values out, never 0.
func TestLibrosaOutputUnknown(t *testing.T) {
	out := librosaOutput(librosaResult(t, librosaSilence))

	for _, k := range []string{"bpm", "bpm_default", "bpm_refined", "beats_count", "key", "scale", "key_confidence", "key_method", "chroma_mean", "spectral_centroid_hz", "mfcc_mean", "onset_rate"} {
		if v, ok := out.Features[k]; ok {
			t.Errorf("features[%s] = %v, want absent", k, v)
		}
	}

	if out.Features["rms_mean"] != 0.0 {
		t.Errorf("a measured zero is kept: %v", out.Features)
	}

	if _, ok := out.Data["beats"]; ok {
		t.Error("empty beats are absent")
	}

	if c, _ := out.Data["tempo_curve"].(map[string]any); len(c) != 1 || c["window_seconds"] != 4.992 {
		t.Errorf("tempo_curve = %v", out.Data["tempo_curve"])
	}

	if len(out.Warnings) != 1 || out.Partial {
		t.Errorf("warnings = %v", out.Warnings)
	}

	// a key without a scale stays (major and minor tie), a zero tempo does not
	r := librosaResult(t, `{"features": {"key": "G", "scale": null, "key_confidence": 0.473, "bpm": 0, "bpm_refined": false}, "data": {}}`)
	out = librosaOutput(r)
	if out.Features["key"] != "G" || out.Features["key_confidence"] != 0.473 || len(out.Features) != 2 {
		t.Errorf("features = %v", out.Features)
	}
}

// TestLibrosaOutputBeats drops beat lists that are not rising seconds of the track.
func TestLibrosaOutputBeats(t *testing.T) {
	for _, beats := range []string{`[1, 0.5]`, `[1, 1]`, `[-1, 2]`, `[1, "x"]`, `[1, 99]`} {
		r := librosaResult(t, `{"audio_seconds": 10, "features": {"bpm": 120, "beats_count": 2}, "data": {"beats": `+beats+`}}`)
		out := librosaOutput(r)
		if _, ok := out.Data["beats"]; ok || !out.Partial || len(out.Warnings) != 1 || out.Features["beats_count"] != nil || out.Features["bpm"] != 120.0 {
			t.Errorf("%s: output = %+v", beats, out)
		}
	}
}

// TestLibrosaService runs ping and run against a fake service.
func TestLibrosaService(t *testing.T) {
	status, body := 200, librosaAnswer
	ready := true

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer secret" && r.URL.Path == "/v1/analyze" {
			t.Errorf("authorization = %q", r.Header.Get("Authorization"))
		}

		switch r.URL.Path {
		case "/ready":
			if !ready {
				w.WriteHeader(503)
				io.WriteString(w, `{"error":{"code":"not_ready","message":"warming up"}}`)
				return
			}

			io.WriteString(w, `{"status":"ready","engine":"librosa","version":"1.0.1"}`)
		case "/v1/analyze":
			if b, _ := io.ReadAll(r.Body); string(b) != "RIFF" || r.Header.Get("Content-Type") != "application/octet-stream" {
				t.Errorf("upload = %q", b)
			}

			w.WriteHeader(status)
			io.WriteString(w, body)
		default:
			t.Errorf("path = %s", r.URL.Path)
		}
	}))
	defer server.Close()

	path := filepath.Join(t.TempDir(), "audio_22050_mono.wav")
	if err := os.WriteFile(path, []byte("RIFF"), 0o600); err != nil {
		t.Fatal(err)
	}

	a := NewLibrosa(ServiceConfig{Enabled: true, URL: server.URL, APIKey: "secret"})
	if a.Name() != "librosa" || a.spec.Name() != audio.WAV22Mono.Name() || a.Check() != nil {
		t.Fatalf("service = %+v", a)
	}

	ctx := context.Background()
	f := &audio.File{Path: path, Spec: audio.WAV22Mono, Duration: 338.36}

	if err := a.ping(ctx); err != nil {
		t.Fatal(err)
	}

	out, err := a.run(ctx, &providers.Request{}, f)
	if err != nil || out.Features["bpm"] != 83.05 || len(out.Data["beats"].([]any)) != 8 {
		t.Fatalf("out = %+v, err = %v", out, err)
	}

	// not ready
	ready = false
	if err := a.ping(ctx); err == nil {
		t.Error("ping of a warming up service")
	}

	// error answers
	for _, c := range []struct {
		status int
		body   string
		code   string
	}{
		{422, `{"error":{"code":"invalid_audio","message":"unable to decode audio"}}`, models.CodeInvalidAudio},
		{422, `{"error":{"code":"too_short","message":"audio is shorter than 1 second"}}`, models.CodeTooShort},
		{429, `{"error":{"code":"busy","message":"analyzer busy"}}`, models.CodeRateLimited},
		{503, `{"error":{"code":"not_ready","message":"warming up"}}`, models.CodeModelUnavailable},
		{504, `{"error":{"code":"timeout","message":"decoding timed out"}}`, models.CodeTimeout},
		{500, `oops`, models.CodeInternal},
	} {
		status, body = c.status, c.body

		_, err := a.run(ctx, &providers.Request{}, f)

		var perr *models.ProviderError
		if !errors.As(err, &perr) || perr.Code != c.code {
			t.Errorf("%d %s: err = %v, want %s", c.status, c.body, err, c.code)
		}
	}

	// the service is gone
	server.Close()

	_, err = a.run(ctx, &providers.Request{}, f)

	var perr *models.ProviderError
	if !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable || !perr.Retryable {
		t.Errorf("err = %v", err)
	}

	// a cancelled job is not a provider failure
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := a.run(cctx, &providers.Request{}, f); !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v", err)
	}
}

// TestLibrosaLive sends a real file to a running service; only with
// LIBROSA_LIVE_URL and LIBROSA_LIVE_FILE (a 22050 Hz mono wav).
func TestLibrosaLive(t *testing.T) {
	url, path := os.Getenv("LIBROSA_LIVE_URL"), os.Getenv("LIBROSA_LIVE_FILE")
	if url == "" || path == "" {
		t.Skip("LIBROSA_LIVE_URL and LIBROSA_LIVE_FILE are not set")
	}

	a := NewLibrosa(ServiceConfig{Enabled: true, URL: url, APIKey: os.Getenv("LIBROSA_LIVE_API_KEY")})
	ctx := context.Background()

	if err := a.ping(ctx); err != nil {
		t.Fatal(err)
	}

	out, err := a.run(ctx, &providers.Request{}, &audio.File{Path: path, Spec: audio.WAV22Mono})
	if err != nil {
		t.Fatal(err)
	}

	r := &models.ProviderResult{}
	parse(r, out, "librosa", "sha", 0)

	bpm, _ := num(out.Features["bpm"])
	if bpm < 30 || bpm > 300 || len(r.Out.Beats) < 10 || out.Features["key"] == nil || out.AudioSeconds == nil {
		t.Fatalf("features = %v, beats = %d", out.Features, len(r.Out.Beats))
	}

	t.Logf("%s %s: %.1f s in %d ms, bpm %v, key %v %v, %d beats, %d features", out.Model, out.Version, *out.AudioSeconds, out.ElapsedMS, out.Features["bpm"], out.Features["key"], out.Features["scale"], len(r.Out.Beats), len(out.Features))
}

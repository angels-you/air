package config

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/angels-you/air/models"
)

// clean starts a test with the variables of the test only.
func clean(t *testing.T, env map[string]string) {
	t.Helper()
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		for _, p := range []string{"NATS_", "OPENAI_", "APP_", "REPORT_", "RUNPOD_", "CLAP_", "WHISPER_", "CONDENSE_", "STRUCTURE_MATH_", "STRUCTURE_GPT_", "ALLOWED_", "ALLOW_", "TEMP_", "NO_TRAINING", "PORT", "PASS", "WEB_", "HEALTH_", "GRPC_"} {
			if strings.HasPrefix(k, p) {
				t.Setenv(k, "")
				os.Unsetenv(k)
			}
		}
	}
	for k, v := range env {
		t.Setenv(k, v)
	}
}

func TestLoadDefaults(t *testing.T) {
	clean(t, map[string]string{"APP_ENV": "development"})

	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}

	if c.NATS.In != "ai.air.in" || c.NATS.ResultGenres != "ai.air.result.genres" || c.NATS.Subject(models.PartComplete) != "ai.air.result.complete" || c.NATS.AckWait != 120*time.Second || c.NATS.KVBucket != "reporter_jobs" {
		t.Fatalf("nats defaults: %+v", c.NATS)
	}
	if c.OpenAI.EmbeddingsModel != "text-embedding-3-small" || c.OpenAI.EmbeddingsDimensions != 1536 {
		t.Fatalf("openai defaults: %+v", c.OpenAI)
	}
	if c.CLAP.SegmentSeconds != 10 || c.Whisper.Model != "base" || !c.Whisper.VocalsOnly || c.Whisper.Mode != "language" || c.Whisper.InstrumentalSkip != 0.9 {
		t.Fatalf("model defaults: %+v %+v", c.CLAP, c.Whisper)
	}
	if c.MaxCost != 0.10 || !c.StrictBudget || c.DefaultProfile != "standard" {
		t.Fatalf("report defaults: %+v", c)
	}

	// condense is off; when on, tracks from 90 s, no limit, the listening models read it
	d := c.Condense
	if d.Enabled || d.URL != "http://air-condense:8080" || d.Timeout != 120*time.Second || d.MinDuration != 90*time.Second || d.MaxSeconds != 0 ||
		d.BlockSeconds != 0 || d.Threshold != 0 || d.MinKeepSeconds != 0 || strings.Join(d.Providers, ",") != "clap,mert,muq,musicnn,panns,whisper,openai_audio,gemini,qwen,qwen_local" {
		t.Fatalf("condense defaults: %+v", d)
	}
}

// TestCondense: the CONDENSE_* keys, the readers as a comma list.
func TestCondense(t *testing.T) {
	clean(t, map[string]string{
		"APP_ENV":                   "development",
		"CONDENSE_ENABLED":          "true",
		"CONDENSE_URL":              "http://127.0.0.1:20012",
		"CONDENSE_MIN_DURATION":     "2m",
		"CONDENSE_MAX_SECONDS":      "90s",
		"CONDENSE_BLOCK_SECONDS":    "8",
		"CONDENSE_THRESHOLD":        "0.75",
		"CONDENSE_MIN_KEEP_SECONDS": "45",
		"CONDENSE_PROVIDERS":        "clap, panns",
	})

	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}

	d := c.Condense
	if !d.Enabled || d.URL != "http://127.0.0.1:20012" || d.MinDuration != 2*time.Minute || d.MaxSeconds != 90*time.Second || d.BlockSeconds != 8 ||
		d.Threshold != 0.75 || d.MinKeepSeconds != 45 || len(d.Providers) != 2 || d.Providers[0] != "clap" || d.Providers[1] != "panns" {
		t.Fatalf("condense: %+v", d)
	}

	clean(t, map[string]string{"APP_ENV": "development", "CONDENSE_THRESHOLD": "1.5"})
	if _, err := Load(); err == nil || !strings.Contains(err.Error(), "CONDENSE_THRESHOLD") {
		t.Fatalf("a threshold over 1: %v", err)
	}
}

func TestLoadEnvAndSecretFile(t *testing.T) {
	dir := t.TempDir()
	secret := filepath.Join(dir, "key")
	os.WriteFile(secret, []byte("sk-test-123\n"), 0o600)

	clean(t, map[string]string{
		"APP_ENV":              "development",
		"OPENAI_API_KEY_FILE":  secret,
		"CLAP_ENABLED":         "true",
		"CLAP_SEGMENT_SECONDS": "5",
		"WHISPER_MODEL":        "medium",
		"NATS_ACK_WAIT":        "30s",
	})

	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}

	if c.OpenAI.APIKey != "sk-test-123" {
		t.Fatalf("secret file: %q", c.OpenAI.APIKey)
	}
	if !c.CLAP.Enabled || c.CLAP.SegmentSeconds != 5 || c.Whisper.Model != "medium" {
		t.Fatalf("embedded: %+v %+v", c.CLAP, c.Whisper)
	}
	if c.NATS.AckWait != 30*time.Second {
		t.Fatalf("ack wait: %v", c.NATS.AckWait)
	}
	if len(c.Secrets()) != 1 {
		t.Fatalf("secrets: %d", len(c.Secrets()))
	}
}

func TestBadValues(t *testing.T) {
	clean(t, map[string]string{"APP_ENV": "development", "TEMP_DIR": "/tmp", "NATS_IN": "music.>", "WORKERS": "0"})

	_, err := Load()
	if err == nil {
		t.Fatal("must fail")
	}
	for _, want := range []string{"TEMP_DIR", "plain subjects", "WORKERS"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("missing %s in %v", want, err)
		}
	}
}

// TestEnvNames: dev, stage and prod are the short names of the environments.
func TestEnvNames(t *testing.T) {
	for short, full := range map[string]string{"dev": "development", "stage": "staging", "prod": "production", "PROD": "production", "test": "test", "development": "development"} {
		if got := Env(short); got != full {
			t.Fatalf("%s: %s, want %s", short, got, full)
		}
	}

	clean(t, map[string]string{"APP_ENV": "stage"})
	c, err := Load()
	if err != nil || c.AppEnv != "staging" {
		t.Fatalf("%v %v", c, err)
	}

	clean(t, map[string]string{"APP_ENV": "qa"})
	if _, err := Load(); err == nil {
		t.Fatal("an unknown env must fail")
	}
}

// TestPage: PORT, PASS and WEB_JOBS; production needs PASS for the page.
func TestPage(t *testing.T) {
	clean(t, map[string]string{"APP_ENV": "dev", "PORT": "11000", "PASS": "12345"})
	c, err := Load()
	if err != nil || c.Port != 11000 || c.Pass != "12345" || c.WebJobs != 2 {
		t.Fatalf("%+v %v", c, err)
	}

	clean(t, map[string]string{"APP_ENV": "prod", "PORT": "11000"})
	_, err = Load()
	if err == nil || !strings.Contains(err.Error(), "PASS is required") {
		t.Fatalf("production page without PASS: %v", err)
	}

	clean(t, map[string]string{"APP_ENV": "dev", "PORT": "8080"})
	_, err = Load()
	if err == nil || !strings.Contains(err.Error(), "HEALTH_PORT") {
		t.Fatalf("the same port: %v", err)
	}
}

// TestGRPC: the GRPC_ keys, off by default; the token is a secret.
func TestGRPC(t *testing.T) {
	clean(t, map[string]string{"APP_ENV": "dev"})
	c, err := Load()
	if err != nil || c.GRPC.Enabled() || c.GRPC.Port != 0 || c.GRPC.Token != "" || c.GRPC.Jobs != 2 {
		t.Fatalf("grpc defaults: %+v %v", c, err)
	}

	clean(t, map[string]string{"APP_ENV": "prod", "GRPC_PORT": "9090", "GRPC_TOKEN": "grpc-token-123", "GRPC_JOBS": "3"})
	c, err = Load()
	if err != nil || !c.GRPC.Enabled() || c.GRPC.Port != 9090 || c.GRPC.Token != "grpc-token-123" || c.GRPC.Jobs != 3 {
		t.Fatalf("grpc: %+v %v", c, err)
	}

	secrets := c.Secrets()
	if len(secrets) != 1 || secrets[0] != "grpc-token-123" {
		t.Fatalf("the token is not a secret: %d", len(secrets))
	}
}

// TestGRPCTokenFile: GRPC_TOKEN_FILE sets the token (a Docker secret).
func TestGRPCTokenFile(t *testing.T) {
	secret := filepath.Join(t.TempDir(), "grpc_token")
	os.WriteFile(secret, []byte("grpc-file-token\n"), 0o600)

	clean(t, map[string]string{"APP_ENV": "prod", "GRPC_PORT": "9090", "GRPC_TOKEN_FILE": secret})
	c, err := Load()
	if err != nil || c.GRPC.Token != "grpc-file-token" {
		t.Fatalf("token file: %v", err)
	}

	secrets := c.Secrets()
	if len(secrets) != 1 || secrets[0] != "grpc-file-token" {
		t.Fatalf("the token of the file is not a secret: %d", len(secrets))
	}
}

// TestGRPCBadValues: the port, the token in every environment, the jobs.
func TestGRPCBadValues(t *testing.T) {
	cases := []struct {
		env  map[string]string
		want string
	}{
		{env: map[string]string{"APP_ENV": "dev", "GRPC_PORT": "70000", "GRPC_TOKEN": "x"}, want: "GRPC_PORT must be 1..65535"},
		{env: map[string]string{"APP_ENV": "dev", "GRPC_PORT": "-1", "GRPC_TOKEN": "x"}, want: "GRPC_PORT must be 1..65535"},
		{env: map[string]string{"APP_ENV": "dev", "GRPC_PORT": "8080", "GRPC_TOKEN": "x"}, want: "GRPC_PORT must differ"},
		{env: map[string]string{"APP_ENV": "dev", "GRPC_PORT": "9090", "HEALTH_PORT": "9090", "GRPC_TOKEN": "x"}, want: "GRPC_PORT must differ"},
		{env: map[string]string{"APP_ENV": "dev", "GRPC_PORT": "11000", "PORT": "11000", "PASS": "12345", "GRPC_TOKEN": "x"}, want: "GRPC_PORT must differ"},
		{env: map[string]string{"APP_ENV": "dev", "GRPC_PORT": "9090"}, want: "GRPC_TOKEN is required"},
		{env: map[string]string{"APP_ENV": "test", "GRPC_PORT": "9090"}, want: "GRPC_TOKEN is required"},
		{env: map[string]string{"APP_ENV": "stage", "GRPC_PORT": "9090"}, want: "GRPC_TOKEN is required"},
		{env: map[string]string{"APP_ENV": "prod", "GRPC_PORT": "9090"}, want: "GRPC_TOKEN is required"},
		{env: map[string]string{"APP_ENV": "dev", "GRPC_JOBS": "0"}, want: "GRPC_JOBS must be at least 1"},
	}

	for _, tc := range cases {
		clean(t, tc.env)
		_, err := Load()
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%v: %v, want %q", tc.env, err, tc.want)
		}
	}
}

// TestBundleConfig checks explicit enablement and separate worker IDs.
func TestBundleConfig(t *testing.T) {
	clean(t, map[string]string{"APP_ENV": "test", "RUNPOD_BUNDLE_FULL": "true", "RUNPOD_ENABLED": "true", "RUNPOD_API": "test"})
	if _, err := Load(); err == nil || !strings.Contains(err.Error(), "RUNPOD_BUNDLE_ENDPOINT") {
		t.Fatal("full bundle must require its endpoint", err)
	}
	t.Setenv("RUNPOD_BUNDLE_ENDPOINT", "four")
	if cfg, err := Load(); err != nil || !cfg.Runpod.BundleFull {
		t.Fatal("full bundle configuration", err)
	}
	clean(t, map[string]string{"APP_ENV": "test", "REPORT_DEFAULT_PROFILE": "runpod_bundle", "RUNPOD_ENABLED": "true", "RUNPOD_API": "test", "RUNPOD_ENDPOINT": "abc"})
	if _, err := Load(); err == nil {
		t.Fatal("missing bundle endpoint accepted")
	}
	t.Setenv("RUNPOD_BUNDLE_ENDPOINT", "abc")
	if _, err := Load(); err == nil {
		t.Fatal("shared CLAP endpoint accepted")
	}
	t.Setenv("RUNPOD_BUNDLE_ENDPOINT", "separate")
	t.Setenv("RUNPOD_BUNDLE_WAIT", "5s")
	c, err := Load()
	if err != nil || c.Runpod.BundleWait != 5*time.Second || c.Runpod.BundleEndpoint != "separate" {
		t.Fatal("bundle settings", err)
	}
	t.Setenv("RUNPOD_BUNDLE_WAIT", "-1s")
	if _, err = Load(); err == nil {
		t.Fatal("negative wait accepted")
	}
}

// TestRunpod checks explicit opt-in, file secrets and URL rejection.
func TestRunpod(t *testing.T) {
	path := filepath.Join(t.TempDir(), "key")
	if err := os.WriteFile(path, []byte("worker-key\n"), 0600); err != nil {
		t.Fatal(err)
	}
	clean(t, map[string]string{
		"APP_ENV": "test", "CLAP_ENABLED": "true", "CLAP_DEVICE": "Runpod",
		"RUNPOD_API_FILE": path, "RUNPOD_ENDPOINT": "abc", "RUNPOD_TIMEOUT": "2m",
		"RUNPOD_ESTIMATE_USD": "0.006",
	})
	if _, err := Load(); err == nil || !strings.Contains(err.Error(), "RUNPOD_ENABLED") {
		t.Fatal("missing opt-in accepted", err)
	}
	t.Setenv("RUNPOD_ENABLED", "true")
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if c.CLAP.Device != "runpod" || c.Runpod.Timeout != 2*time.Minute || c.Runpod.EstimateUSD != 0.006 || c.Runpod.API != "worker-key" || !slices.Contains(c.Secrets(), c.Runpod.API) {
		t.Fatal("Runpod configuration or redaction missing")
	}
	for _, id := range []string{"", "https://example.org", "abc.test", "abc/path", "abc@host"} {
		t.Setenv("RUNPOD_ENDPOINT", id)
		if _, err := Load(); err == nil || !strings.Contains(err.Error(), "RUNPOD_ENDPOINT") {
			t.Fatal("invalid endpoint accepted", id, err)
		}
	}
	t.Setenv("CLAP_DEVICE", "cpu")
	if _, err := Load(); err != nil {
		t.Fatal("local CLAP requires Runpod", err)
	}
}

// TestStructureMath checks the time units and invalid ranges of the built-in fallback.
func TestStructureMath(t *testing.T) {
	clean(t, map[string]string{"APP_ENV": "development", "STRUCTURE_MATH_MIN_DURATION": "10s", "STRUCTURE_MATH_MAX_DURATION": "9m", "STRUCTURE_MATH_SMOOTH_WINDOW": "1s", "STRUCTURE_MATH_FEATURE_STEP": "250ms", "STRUCTURE_MATH_BOUNDARY_WINDOW": "0s", "STRUCTURE_MATH_SPLIT_WINDOW": "20s"})
	cfg, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	c := cfg.StructureMath
	if c.MinDuration != 10*time.Second || c.MaxDuration != 9*time.Minute || c.SmoothWindow != time.Second || c.FeatureStep != 250*time.Millisecond || c.BoundaryWindow != 0 || c.SplitWindow != 20*time.Second {
		t.Fatalf("%+v", c)
	}
	t.Setenv("STRUCTURE_MATH_MAX_DURATION", "5s")
	if _, err := Load(); err == nil || !strings.Contains(err.Error(), "STRUCTURE_MATH_MAX_DURATION") {
		t.Fatal(err)
	}
}

// TestStructureGPT verifies independent model and timeout configuration.
func TestStructureGPT(t *testing.T) {
	clean(t, map[string]string{"APP_ENV": "development", "STRUCTURE_GPT_MODEL": "vision", "STRUCTURE_GPT_TIMEOUT": "30s", "OPENAI_SUMMARY_MODEL": "text"})
	c, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	if !c.StructureGPT.Enabled || c.StructureGPT.Model != "vision" || c.StructureGPT.Timeout != 30*time.Second || c.OpenAI.SummaryModel != "text" {
		t.Fatal(c.StructureGPT)
	}
}

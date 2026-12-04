package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// clean starts a test with the variables of the test only.
func clean(t *testing.T, env map[string]string) {
	t.Helper()
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		for _, p := range []string{"NATS_", "OPENAI_", "APP_", "REPORT_", "CLAP_", "WHISPER_", "ALLOWED_", "ALLOW_", "TEMP_", "NO_TRAINING", "PORT", "PASS", "WEB_", "HEALTH_"} {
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

	if c.NATS.In != "music.report.in" || c.NATS.AckWait != 120*time.Second || c.NATS.KVBucket != "reporter_jobs" {
		t.Fatalf("nats defaults: %+v", c.NATS)
	}
	if c.OpenAI.EmbeddingsModel != "text-embedding-3-small" || c.OpenAI.EmbeddingsDimensions != 1536 {
		t.Fatalf("openai defaults: %+v", c.OpenAI)
	}
	if c.CLAP.SegmentSeconds != 10 || c.Whisper.Model != "small" || !c.Whisper.VocalsOnly {
		t.Fatalf("model defaults: %+v %+v", c.CLAP, c.Whisper)
	}
	if c.MaxCost != 0.10 || !c.StrictBudget || c.DefaultProfile != "standard" {
		t.Fatalf("report defaults: %+v", c)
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
		"ALLOWED_INPUT_HOSTS":  "a.example.com,b.example.com",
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
	if len(c.AllowedInputHosts) != 2 || c.NATS.AckWait != 30*time.Second {
		t.Fatalf("lists: %+v %v", c.AllowedInputHosts, c.NATS.AckWait)
	}
	if len(c.Secrets()) != 1 {
		t.Fatalf("secrets: %d", len(c.Secrets()))
	}
}

func TestProductionRules(t *testing.T) {
	clean(t, map[string]string{"APP_ENV": "production", "ALLOW_INSECURE_INPUT": "true", "NO_TRAINING_REQUIRED": "false"})

	_, err := Load()
	if err == nil {
		t.Fatal("production without hosts must fail")
	}
	for _, want := range []string{"ALLOWED_INPUT_HOSTS", "ALLOW_INSECURE_INPUT", "NO_TRAINING_REQUIRED"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("missing %s in %v", want, err)
		}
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

	clean(t, map[string]string{"APP_ENV": "prod", "ALLOWED_INPUT_HOSTS": "s.example.com", "PORT": "11000"})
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

// Package config holds the AIR settings from the environment (envy, the
// keys of the specification: NATS_URL, OPENAI_SUMMARY_MODEL, ...). Every
// key has a default except credentials; cmd/.env.example lists them all.
// Secrets may come from files: KEY_FILE=/run/secrets/key sets KEY
// (Docker secrets). Load reports every invalid key at once.
package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/monopolly/envy"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/acrcloud"
	"github.com/angels-you/air/internal/providers/audd"
	"github.com/angels-you/air/internal/providers/gemini"
	"github.com/angels-you/air/internal/providers/lastfm"
	"github.com/angels-you/air/internal/providers/local"
	"github.com/angels-you/air/internal/providers/musicbrainz"
	"github.com/angels-you/air/internal/providers/openai"
	"github.com/angels-you/air/internal/providers/qwen"
	"github.com/angels-you/air/internal/providers/reccobeats"
	"github.com/angels-you/air/internal/runpod"
	structuremath "github.com/angels-you/air/services/structure-math"
)

// Config holds every setting.
type Config struct {
	AppName    string `env:"APP_NAME"`
	AppEnv     string `env:"APP_ENV"` // production, staging, development, test (prod, stage, dev)
	AppVersion string `env:"APP_VERSION"`
	WorkerID   string `env:"WORKER_ID"`
	LogLevel   string `env:"LOG_LEVEL"`
	LogFormat  string `env:"LOG_FORMAT"` // json or text

	// report
	Language       string        `env:"REPORT_LANGUAGE"`
	DefaultProfile string        `env:"REPORT_DEFAULT_PROFILE"`
	MaxCost        float64       `env:"REPORT_MAX_COST"` // USD per job
	StrictBudget   bool          `env:"REPORT_STRICT_BUDGET"`
	Timeout        time.Duration `env:"REPORT_TIMEOUT"` // a whole job

	// concurrency
	Workers             int `env:"WORKERS"`              // jobs at once
	ProviderConcurrency int `env:"PROVIDER_CONCURRENCY"` // providers of one job at once
	CPUConcurrency      int `env:"CPU_CONCURRENCY"`      // local cpu inference of the instance
	GPUConcurrency      int `env:"GPU_CONCURRENCY"`      // local gpu inference of the instance

	// download and audio
	DownloadTimeout  time.Duration `env:"DOWNLOAD_TIMEOUT"`
	DownloadMaxSize  int64         `env:"DOWNLOAD_MAX_SIZE"`  // bytes
	AudioMaxDuration float64       `env:"AUDIO_MAX_DURATION"` // seconds
	FFprobe          string        `env:"FFPROBE_PATH"`

	// http of the providers
	HTTPTimeout    time.Duration `env:"HTTP_TIMEOUT"`
	HTTPMaxRetries int           `env:"HTTP_MAX_RETRIES"`

	// folders
	TempDir    string        `env:"TEMP_DIR"`
	ModelsDir  string        `env:"MODELS_DIR"`
	TempTTL    time.Duration `env:"TEMP_TTL"`
	ConfigDir  string        `env:"CONFIG_DIR"`  // profiles.json, pricing.json
	PromptsDir string        `env:"PROMPTS_DIR"` // music_reporter.md, audio_analysis.md
	SchemasDir string        `env:"SCHEMAS_DIR"` // *.json schemas

	// service
	HealthPort      int           `env:"HEALTH_PORT"`
	MetricsEnabled  bool          `env:"METRICS_ENABLED"`
	ShutdownTimeout time.Duration `env:"SHUTDOWN_TIMEOUT"`
	ProgressEnabled bool          `env:"PROGRESS_ENABLED"`

	// the check page (internal/web): off unless PORT is set
	Port    int    `env:"PORT"`     // 0: no page
	Pass    string `env:"PASS"`     // the password of the page; empty: none (required in production)
	WebJobs int    `env:"WEB_JOBS"` // checks of the page at once; more wait

	// the gRPC server (internal/grpc): off unless GRPC_PORT is set
	GRPC GRPC `prefix:"GRPC_"`

	// report contents
	RawResults       bool `env:"RAW_RESULTS"`
	EmbeddingsOn     bool `env:"EMBEDDINGS_ENABLED"`
	EmbeddingsInline int  `env:"EMBEDDINGS_MAX_INLINE_BYTES"`
	EmbeddingsL2     bool `env:"EMBEDDINGS_NORMALIZE"`

	NATS NATS `prefix:"NATS_"`

	// providers
	FFmpeg        local.FFmpegConfig      `prefix:"FFMPEG_"`
	Chromaprint   local.ChromaprintConfig `prefix:"CHROMAPRINT_"`
	Librosa       local.ServiceConfig     `prefix:"LIBROSA_"`
	Essentia      local.ServiceConfig     `prefix:"ESSENTIA_"`
	Runpod        runpod.Config           `prefix:"RUNPOD_"`
	CLAP          local.CLAPConfig        `prefix:"CLAP_"`
	Demucs        local.ServiceConfig     `prefix:"DEMUCS_"`
	Whisper       local.WhisperConfig     `prefix:"WHISPER_"`
	AllInOne      local.ServiceConfig     `prefix:"ALLINONE_"`
	StructureGPT  openai.StructureConfig  `prefix:"STRUCTURE_GPT_"`
	StructureMath structuremath.Config    `prefix:"STRUCTURE_MATH_"`
	SongFormer    local.ServiceConfig     `prefix:"SONGFORMER_"`
	MusiCNN       local.ServiceConfig     `prefix:"MUSICNN_"`
	MERT          local.MERTConfig        `prefix:"MERT_"`
	MuQ           local.MuQConfig         `prefix:"MUQ_"`
	PANNs         local.ServiceConfig     `prefix:"PANNS_"`
	BasicPitch    local.ServiceConfig     `prefix:"BASICPITCH_"`
	Condense      local.CondenseConfig    `prefix:"CONDENSE_"`

	OpenAI      openai.Config      `prefix:"OPENAI_"`
	Gemini      gemini.Config      `prefix:"GEMINI_"`
	Qwen        qwen.Config        `prefix:"QWEN_"`
	QwenLocal   qwen.Config        `prefix:"QWEN_LOCAL_"`
	ReccoBeats  reccobeats.Config  `prefix:"RECCOBEATS_"`
	MusicBrainz musicbrainz.Config `prefix:"MUSICBRAINZ_"`
	LastFM      lastfm.Config      `prefix:"LASTFM_"`
	AudD        audd.Config        `prefix:"AUDD_"`
	ACRCloud    acrcloud.Config    `prefix:"ACRCLOUD_"`

	Cyanite    providers.PendingConfig `prefix:"CYANITE_"`
	Bridge     providers.PendingConfig `prefix:"BRIDGE_"`
	MusiMap    providers.PendingConfig `prefix:"MUSIMAP_"`
	AIMS       providers.PendingConfig `prefix:"AIMS_"`
	MusicAtlas providers.PendingConfig `prefix:"MUSICATLAS_"`
	TrackTag   providers.PendingConfig `prefix:"TRACKTAG_"`
}

// Load applies the defaults, the .env files (the environment wins), the
// *_FILE secrets and the environment, then validates.
func Load(files ...string) (*Config, error) {
	a := Defaults()

	for _, name := range files {
		err := envy.File(name)
		if err != nil {
			return nil, err
		}
	}

	err := Secrets()
	if err != nil {
		return nil, err
	}

	err = envy.Parse(a)
	if err != nil {
		return nil, err
	}

	a.derive()

	err = a.Validate()
	if err != nil {
		return nil, err
	}

	return a, nil
}

// Secrets sets KEY from the file of KEY_FILE when KEY is unset: Docker
// secrets mounted under /run/secrets.
func Secrets() error {
	for _, kv := range os.Environ() {
		key, path, ok := strings.Cut(kv, "=")
		if !ok || !strings.HasSuffix(key, "_FILE") || path == "" {
			continue
		}

		target := strings.TrimSuffix(key, "_FILE")
		if os.Getenv(target) != "" {
			continue
		}

		data, err := os.ReadFile(path)
		if err != nil {
			return fmt.Errorf("config: %s: %w", key, err)
		}

		os.Setenv(target, strings.TrimSpace(string(data)))
	}

	return nil
}

// Defaults is a config with the defaults only.
func Defaults() *Config {
	a := &Config{}
	a.defaults()

	return a
}

// defaults are the values of the specification.
func (a *Config) defaults() {
	a.AppName = "reporter"
	a.AppEnv = "production"
	a.AppVersion = "1.0.0"
	a.WorkerID = hostname()
	a.LogLevel = "info"
	a.LogFormat = "json"

	a.Language = "en"
	a.DefaultProfile = "standard"
	a.MaxCost = 0.10
	a.StrictBudget = true
	a.Timeout = 900 * time.Second

	a.Workers = 2
	a.ProviderConcurrency = 4
	a.CPUConcurrency = 2
	a.GPUConcurrency = 1

	a.DownloadTimeout = 120 * time.Second
	a.DownloadMaxSize = 209715200
	a.AudioMaxDuration = 1800
	a.FFprobe = "ffprobe"

	a.HTTPTimeout = 120 * time.Second
	a.HTTPMaxRetries = 3

	a.TempDir = "/tmp/reporter"
	a.ModelsDir = "/models"
	a.TempTTL = 3600 * time.Second
	a.ConfigDir = "/etc/reporter/config"
	a.PromptsDir = "/etc/reporter/prompts"
	a.SchemasDir = "/etc/reporter/schemas"

	a.HealthPort = 8080
	a.MetricsEnabled = true
	a.ShutdownTimeout = 60 * time.Second
	a.ProgressEnabled = true

	a.Port = 0
	a.Pass = ""
	a.WebJobs = 2

	a.GRPC.defaults()

	a.RawResults = false
	a.EmbeddingsOn = true
	a.EmbeddingsInline = 262144
	a.EmbeddingsL2 = true

	a.NATS.defaults()

	a.FFmpeg = local.FFmpegConfig{Enabled: true, Path: "ffmpeg", Timeout: 300 * time.Second}
	a.Chromaprint = local.ChromaprintConfig{Enabled: true, Path: "fpcalc", Length: 120, Timeout: 120 * time.Second}

	// every local model is its own container of services/
	model := func(enabled bool, url, name string, timeout time.Duration) local.ServiceConfig {
		return local.ServiceConfig{Enabled: enabled, URL: url, Model: name, Device: "cpu", Timeout: timeout}
	}
	a.Librosa = model(true, "http://air-librosa:8091", "librosa", 300*time.Second)
	a.Essentia = model(false, "http://air-essentia:8080", "", 300*time.Second)
	a.Runpod = runpod.Config{Timeout: 300 * time.Second, EstimateUSD: 0.01}
	a.CLAP = local.CLAPConfig{ServiceConfig: model(false, "http://air-clap:8080", "laion/larger_clap_music_and_speech", 300*time.Second), Checkpoint: "195c3a3e68faebb3e2088b9a79e79b43ddbda76b", SegmentSeconds: 10, SegmentOverlap: 2, Top: 10}
	a.Demucs = model(false, "http://air-demucs:8080", "htdemucs", 1500*time.Second)
	a.Whisper = local.WhisperConfig{ServiceConfig: model(false, "http://air-whisper:8080", "base", 1500*time.Second), ComputeType: "int8", VocalsOnly: true, Mode: local.WhisperLanguage, InstrumentalSkip: local.WhisperInstrumentalSkip}
	a.AllInOne = model(false, "http://air-allinone:8090", "harmonix-all", 1800*time.Second)
	a.StructureGPT = openai.StructureConfig{Enabled: true, Timeout: 90 * time.Second}
	a.StructureMath = structuremath.Defaults()
	a.SongFormer = model(false, "http://air-songformer:8080", "SongFormer", 900*time.Second)
	a.MusiCNN = model(false, "http://air-musicnn:8090", "", 300*time.Second)
	a.MERT = local.MERTConfig{ServiceConfig: model(false, "http://air-mert:8080", "m-a-p/MERT-v1-95M", 300*time.Second), Revision: "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"}
	a.MuQ = local.MuQConfig{ServiceConfig: model(false, "http://air-muq:8090", "", 900*time.Second)}
	a.PANNs = model(false, "http://air-panns:8080", "", 300*time.Second)
	a.BasicPitch = model(false, "http://air-basicpitch:8080", "basic-pitch", 300*time.Second)
	a.Condense = local.CondenseConfig{ServiceConfig: model(false, "http://air-condense:8080", "", 120*time.Second), MinDuration: 90 * time.Second, Providers: append([]string(nil), local.CondenseReaders...)}

	a.OpenAI.Defaults()
	a.Gemini.Defaults()
	a.Qwen.Defaults()
	a.QwenLocal.LocalDefaults()
	a.ReccoBeats.Defaults()
	a.MusicBrainz.Defaults()
	a.LastFM.Defaults()
	a.AudD.Defaults()
	a.ACRCloud.Defaults()
}

// derive fills the values made of other keys.
func (a *Config) derive() {
	a.AppEnv = Env(a.AppEnv)
	a.CLAP.Device = strings.ToLower(strings.TrimSpace(a.CLAP.Device))

	if a.FFmpeg.Probe == "" {
		a.FFmpeg.Probe = a.FFprobe
	}

	// a test or development instance may reach mock servers
	if a.AppEnv != "production" {
		a.OpenAI.Insecure = a.OpenAI.Insecure || strings.HasPrefix(a.OpenAI.BaseURL, "http://")
	}
}

// Env is the full name of an environment: dev, stage and prod are the
// short names of development, staging and production.
func Env(name string) string {
	name = strings.ToLower(strings.TrimSpace(name))

	switch name {
	case "dev", "develop", "local":
		return "development"
	case "stage", "stg":
		return "staging"
	case "prod", "prd":
		return "production"
	}

	return name
}

// hostname is the container id in docker.
func hostname() string {
	name, err := os.Hostname()
	if err != nil || name == "" {
		return "reporter"
	}

	return "reporter-" + name
}

// Validate checks every key; one line per problem.
func (a *Config) Validate() error {
	var errs []error

	switch a.AppEnv {
	case "production", "staging", "development", "test":
	default:
		errs = append(errs, errors.New("config: APP_ENV must be prod, stage, dev or test (production, staging, development)"))
	}

	if a.Port < 0 || a.Port > 65535 {
		errs = append(errs, errors.New("config: PORT must be 1..65535, or empty for no check page"))
	}

	if a.Port > 0 && a.Port == a.HealthPort {
		errs = append(errs, errors.New("config: PORT and HEALTH_PORT must differ"))
	}

	if a.WebJobs < 1 {
		errs = append(errs, errors.New("config: WEB_JOBS must be at least 1"))
	}

	if a.Port > 0 && a.Pass == "" && a.AppEnv == "production" {
		errs = append(errs, errors.New("config: PASS is required in production when the check page (PORT) is on"))
	}

	switch strings.ToLower(a.LogLevel) {
	case "debug", "info", "warn", "error":
	default:
		errs = append(errs, errors.New("config: LOG_LEVEL must be debug, info, warn or error"))
	}

	switch a.LogFormat {
	case "json", "text":
	default:
		errs = append(errs, errors.New("config: LOG_FORMAT must be json or text"))
	}

	if a.Language == "" || len(a.Language) > 8 {
		errs = append(errs, errors.New("config: REPORT_LANGUAGE must be a language code such as en"))
	}

	if a.MaxCost < 0 {
		errs = append(errs, errors.New("config: REPORT_MAX_COST must not be negative"))
	}

	if a.Timeout < time.Minute {
		errs = append(errs, errors.New("config: REPORT_TIMEOUT must be at least 1m"))
	}

	for key, v := range map[string]int{"WORKERS": a.Workers, "PROVIDER_CONCURRENCY": a.ProviderConcurrency, "CPU_CONCURRENCY": a.CPUConcurrency, "GPU_CONCURRENCY": a.GPUConcurrency} {
		if v < 1 || v > 256 {
			errs = append(errs, fmt.Errorf("config: %s must be within 1..256", key))
		}
	}

	if a.DownloadTimeout <= 0 || a.DownloadTimeout >= a.Timeout {
		errs = append(errs, errors.New("config: DOWNLOAD_TIMEOUT must be positive and shorter than REPORT_TIMEOUT"))
	}

	if a.DownloadMaxSize <= 0 {
		errs = append(errs, errors.New("config: DOWNLOAD_MAX_SIZE must be positive"))
	}

	if a.AudioMaxDuration <= 0 {
		errs = append(errs, errors.New("config: AUDIO_MAX_DURATION must be positive"))
	}

	if a.HTTPMaxRetries < 0 || a.HTTPMaxRetries > 10 {
		errs = append(errs, errors.New("config: HTTP_MAX_RETRIES must be within 0..10"))
	}

	if a.Condense.MinDuration < 0 || a.Condense.MaxSeconds < 0 || a.Condense.BlockSeconds < 0 || a.Condense.MinKeepSeconds < 0 || a.Condense.Threshold < 0 || a.Condense.Threshold > 1 {
		errs = append(errs, errors.New("config: CONDENSE_MIN_DURATION, CONDENSE_MAX_SECONDS, CONDENSE_BLOCK_SECONDS and CONDENSE_MIN_KEEP_SECONDS must not be negative, CONDENSE_THRESHOLD must be within 0..1"))
	}

	if a.CLAP.Enabled && a.CLAP.Device == "runpod" {
		errs = append(errs, a.Runpod.Check())
	}
	if a.Runpod.BundleFull || a.Runpod.BundleEndpoint != "" || a.DefaultProfile == "runpod_bundle" {
		_, err := a.Runpod.BundleConfig()
		errs = append(errs, err)
	}

	if a.StructureGPT.Enabled && a.StructureGPT.Timeout <= 0 {
		errs = append(errs, errors.New("config: STRUCTURE_GPT_TIMEOUT must be positive"))
	}
	errs = append(errs, a.StructureMath.Validate())
	errs = append(errs, a.validateDirs()...)
	errs = append(errs, a.NATS.validate()...)
	errs = append(errs, a.GRPC.validate(a.HealthPort, a.Port)...)
	errs = append(errs, a.OpenAI.Validate()...)

	if a.HealthPort < 1 || a.HealthPort > 65535 {
		errs = append(errs, errors.New("config: HEALTH_PORT must be a port"))
	}

	return errors.Join(errs...)
}

// validateDirs checks the folders: the temp folder is never a system root.
func (a *Config) validateDirs() (errs []error) {
	clean := filepath.Clean(a.TempDir)
	switch {
	case !filepath.IsAbs(clean):
		errs = append(errs, errors.New("config: TEMP_DIR must be an absolute path"))
	case strings.Count(clean, string(filepath.Separator)) < 2:
		errs = append(errs, fmt.Errorf("config: TEMP_DIR %s is too close to the root: use a dedicated folder such as /tmp/reporter", clean))
	}

	if a.TempTTL < a.Timeout {
		errs = append(errs, errors.New("config: TEMP_TTL must not be shorter than REPORT_TIMEOUT (active jobs would be cleaned)"))
	}

	for key, dir := range map[string]string{"CONFIG_DIR": a.ConfigDir, "PROMPTS_DIR": a.PromptsDir, "SCHEMAS_DIR": a.SchemasDir} {
		if dir == "" {
			errs = append(errs, fmt.Errorf("config: %s is required", key))
		}
	}

	return
}

// Path of a file of CONFIG_DIR.
func (a *Config) Path(name string) string {
	return filepath.Join(a.ConfigDir, name)
}

// Secrets are the values that never reach a log.
func (a *Config) Secrets() []string {
	list := []string{
		a.NATS.Token, a.NATS.Password,
		a.OpenAI.APIKey, a.Gemini.APIKey, a.Qwen.APIKey, a.QwenLocal.APIKey,
		a.ReccoBeats.APIKey, a.LastFM.APIKey, a.AudD.APIKey,
		a.ACRCloud.AccessKey, a.ACRCloud.AccessSecret,
		a.Cyanite.APIKey, a.Bridge.APIKey, a.MusiMap.APIKey, a.AIMS.APIKey, a.MusicAtlas.APIKey, a.TrackTag.APIKey,
		a.Pass, a.GRPC.Token, a.Runpod.API,
	}

	var out []string
	for _, s := range list {
		if s != "" {
			out = append(out, s)
		}
	}

	return out
}

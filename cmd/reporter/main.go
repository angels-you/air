// Command air runs the AIR music reporter: it reads the environment,
// checks ffmpeg, loads the profiles, the prices, the
// prompts and the schemas, registers every provider, cleans the temp
// folder, starts the health server and pulls jobs from NATS until SIGTERM
// or SIGINT.
//
//	air            run the worker
//	air health     exit 0 when the health server of a running air answers (docker HEALTHCHECK)
//	air version    print the version
//	air providers  print the state of every provider as JSON and exit
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/angels-you/air/internal/aggregate"
	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/config"
	"github.com/angels-you/air/internal/downloader"
	"github.com/angels-you/air/internal/genres"
	airgrpc "github.com/angels-you/air/internal/grpc"
	"github.com/angels-you/air/internal/health"
	"github.com/angels-you/air/internal/jobs"
	"github.com/angels-you/air/internal/logx"
	"github.com/angels-you/air/internal/metrics"
	airnats "github.com/angels-you/air/internal/nats"
	"github.com/angels-you/air/internal/pricing"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/acrcloud"
	"github.com/angels-you/air/internal/providers/audd"
	"github.com/angels-you/air/internal/providers/gemini"
	"github.com/angels-you/air/internal/providers/lastfm"
	"github.com/angels-you/air/internal/providers/local"
	"github.com/angels-you/air/internal/providers/multimodal"
	"github.com/angels-you/air/internal/providers/musicbrainz"
	"github.com/angels-you/air/internal/providers/openai"
	"github.com/angels-you/air/internal/providers/qwen"
	"github.com/angels-you/air/internal/providers/reccobeats"
	"github.com/angels-you/air/internal/runpod"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/internal/web"
	"github.com/angels-you/air/models"
)

func main() {
	a := &app{}

	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "health":
			os.Exit(a.health())
		case "version":
			fmt.Println(version())
			os.Exit(0)
		case "providers":
			os.Exit(a.providers())
		}
	}

	os.Exit(a.run())
}

// app is one run of air.
type app struct {
	cfg      *config.Config
	log      *slog.Logger
	metrics  *metrics.Metrics
	tools    *audio.Tools
	registry *providers.Registry
	profiles *providers.Profiles
	runner   *providers.Runner
	summary  *openai.Summary
	pipeline *jobs.Pipeline
	nats     *airnats.Consumer
	wg       sync.WaitGroup
	errc     chan error
}

// run starts air and waits for a signal; the exit code.
func (a *app) run() int {
	err := a.configure()
	if err != nil {
		fmt.Fprintf(os.Stderr, "air: %s\n", strings.ReplaceAll(err.Error(), "\n", "\n  "))
		return 1
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()

	err = a.start(ctx)
	if err != nil {
		a.log.Error("air: start failed", "error", err.Error())
		return 1
	}

	a.errc = make(chan error, 4)
	a.serve(ctx)

	code := 0
	select {
	case <-ctx.Done():
		a.log.Info("air: stopping", "shutdown", a.cfg.ShutdownTimeout.String())
	case err = <-a.errc:
		a.log.Error("air: a server failed", "error", err.Error())
		code = 1
		stop()
	}

	a.wg.Wait()
	a.log.Info("air: stopped")
	return code
}

// configure reads the environment (and the .env files when present), the
// json configuration, the prompts and the schemas; registers the providers.
func (a *app) configure() error {
	// .env, .env.providers, .env.common of the working folder, then of its
	// cmd/ (a run from the repository root: make run): the first wins on a
	// duplicate key; the environment wins over all. In the image there are
	// none: docker passes the files as the environment.
	var files []string
	for _, dir := range []string{"", "cmd"} {
		for _, name := range []string{".env", ".env.providers", ".env.common"} {
			path := filepath.Join(dir, name)
			if _, err := os.Stat(path); err == nil {
				files = append(files, path)
			}
		}
	}

	cfg, err := config.Load(files...)
	if err != nil {
		return fmt.Errorf("the configuration is not valid:\n%w", err)
	}
	cfg.AppVersion = firstNonEmpty(os.Getenv("AIR_VERSION"), cfg.AppVersion)
	if !cfg.EmbeddingsOn {
		cfg.OpenAI.EmbeddingsEnabled = false
	}

	a.cfg = cfg
	a.log = logx.New(os.Stdout, cfg.LogLevel, cfg.LogFormat, cfg.Secrets()...)
	a.metrics = &metrics.Metrics{}
	a.tools = &audio.Tools{FFmpeg: cfg.FFmpeg.Path, FFprobe: cfg.FFmpeg.Probe}

	return a.build()
}

// build loads the files and registers every provider.
func (a *app) build() error {
	cfg := a.cfg

	profiles, err := providers.LoadProfiles(cfg.Path("profiles.json"))
	if err != nil {
		return err
	}

	prices, err := pricing.Load(cfg.Path("pricing.json"))
	if err != nil {
		return err
	}

	// The optional flat reservation is a budget estimate, never the Runpod bill.
	if cfg.CLAP.Enabled && cfg.CLAP.Device == "runpod" && cfg.Runpod.EstimateUSD > 0 {
		if entry, _ := prices.Find("clap", cfg.CLAP.Model); entry == nil {
			prices.Prices = append(prices.Prices, pricing.Price{Provider: "clap", Model: "*", PerTrack: &cfg.Runpod.EstimateUSD})
		}
	}
	if cfg.Runpod.BundleEndpoint != "" && cfg.Runpod.EstimateUSD > 0 {
		if entry, _ := prices.Find(models.RunpodBundle, runpod.BundleVersion); entry == nil {
			prices.Prices = append(prices.Prices, pricing.Price{Provider: models.RunpodBundle, Model: "*", PerTrack: &cfg.Runpod.EstimateUSD})
		}
	}
	a.profiles = profiles
	if _, ok := profiles.Get(cfg.DefaultProfile); !ok {
		return fmt.Errorf("REPORT_DEFAULT_PROFILE %q is not in profiles.json", cfg.DefaultProfile)
	}

	a.registry = &providers.Registry{
		BundleFull: cfg.Runpod.BundleFull,
		Profiles:   profiles,
		RawResults: cfg.RawResults,
	}

	err = a.register()
	if err != nil {
		return err
	}

	a.runner = &providers.Runner{
		Pricing:             prices,
		StrictBudget:        cfg.StrictBudget,
		ProviderConcurrency: cfg.ProviderConcurrency,
		Observer:            a.metrics,
		Log:                 a.log,
		Grace:               10 * time.Second,
		DefaultTimeout:      cfg.HTTPTimeout,
		CPU:                 cfg.CPUConcurrency,
		GPU:                 cfg.GPUConcurrency,
	}

	var jobSchema *schema.Schema
	if path := filepath.Join(cfg.SchemasDir, "job.json"); exists(path) {
		jobSchema, err = schema.Load(path)
		if err != nil {
			return err
		}
	}

	a.pipeline = &jobs.Pipeline{
		Settings: jobs.Settings{
			AppVersion:       cfg.AppVersion,
			DownloadTimeout:  cfg.DownloadTimeout,
			TempDir:          cfg.TempDir,
			DefaultProfile:   cfg.DefaultProfile,
			Language:         cfg.Language,
			MaxCost:          cfg.MaxCost,
			AudioMaxDuration: cfg.AudioMaxDuration,
			AudioMinDuration: 1,
			Normalize:        cfg.EmbeddingsL2,
			InlineEmbeddings: cfg.EmbeddingsInline,
			MaxSimilarTracks: 20,
			MaxSimArtists:    30,
		},
		Registry: a.registry,
		Runner:   a.runner,
		Tools:    a.tools,
		Downloader: &downloader.Downloader{
			UserAgent: "air/" + cfg.AppVersion,
			MaxSize:   cfg.DownloadMaxSize,
		},
		JobSchema: jobSchema,
		Summary:   a.summary,
		Metrics:   a.metrics,
		Log:       a.log,
	}

	return nil
}

// register adds every provider, enabled or not: a disabled one shows as
// disabled in the reports. A new provider is one more line here.
func (a *app) register() error {
	cfg := a.cfg
	r := a.registry
	m := a.metrics
	lang := cfg.Language

	agg := aggregate.Options{
		MaxSimilarTracks: 20, MaxSimilarArtists: 30, Normalize: cfg.EmbeddingsL2,
		WantLyrics: true, WantStructure: true, WantArtists: true, WantTracks: true,
		WantAudioEmbed: true, WantTextEmbed: true, WantFingerprint: true,
	}

	// the summary prompt and schema: the report depends on them
	if cfg.OpenAI.Enabled {
		prompt, err := openai.LoadPrompt(filepath.Join(cfg.PromptsDir, "music_reporter.md"))
		if err != nil {
			return err
		}

		s, err := schema.Load(filepath.Join(cfg.SchemasDir, "music_summary.json"))
		if err != nil {
			return err
		}

		a.summary = openai.NewSummary(cfg.OpenAI, prompt, s, lang, agg, m)
		a.summary.Vocabulary = vocabulary(cfg.PromptsDir)

		// the genre reference: with it a report names only its genres
		ref := filepath.Join(cfg.PromptsDir, "refgenres.txt")
		if exists(ref) {
			g, err := genres.Load(ref)
			if err != nil {
				return err
			}

			err = a.summary.UseGenres(g)
			if err != nil {
				return err
			}

			a.log.Info("air: genre reference", "genres", len(g.List), "sha256", g.SHA256[:12])
		}
	}

	// the prompt and schema of the audio models
	kit, err := multimodal.LoadKit(filepath.Join(cfg.PromptsDir, "audio_analysis.md"), filepath.Join(cfg.SchemasDir, "audio_analysis.json"))
	if err != nil {
		if cfg.OpenAI.AudioEnabled || cfg.Gemini.Enabled || cfg.Qwen.Enabled || cfg.QwenLocal.Enabled {
			return err
		}
		kit = &multimodal.Kit{}
	}

	// mandatory and local
	r.Register(local.NewFFmpeg(cfg.FFmpeg, a.tools))
	r.Register(local.NewChromaprint(cfg.Chromaprint))
	r.Register(local.NewLibrosa(cfg.Librosa))
	// before its readers: the cut list of the version without repeats
	r.Register(local.NewCondense(cfg.Condense))
	r.Register(local.NewDemucs(cfg.Demucs))
	r.Register(local.NewWhisper(cfg.Whisper))
	// the zero-shot dictionaries of clap are the prompts of AIR
	clap := cfg.CLAP
	clap.Runpod = cfg.Runpod
	if clap.PromptsDir == "" {
		clap.PromptsDir = cfg.PromptsDir
	}
	r.Register(local.NewCLAP(clap))
	r.Register(local.NewBundle(clap))
	r.Register(local.NewAllInOne(cfg.AllInOne))
	r.Register(local.NewSongFormer(cfg.SongFormer))
	var structurePrompt *openai.Prompt
	var structureSchema *schema.Schema
	if cfg.OpenAI.Enabled && cfg.StructureGPT.Enabled {
		structurePrompt, err = openai.LoadPrompt(filepath.Join(cfg.PromptsDir, "structure_gpt.md"))
		if err != nil {
			return err
		}
		structureSchema, err = schema.Load(filepath.Join(cfg.SchemasDir, "structure_gpt.json"))
		if err != nil {
			return err
		}
	}
	r.Register(openai.NewStructure(cfg.OpenAI, cfg.StructureGPT, structurePrompt, structureSchema, m))
	r.Register(local.NewStructureMath(cfg.StructureMath))
	r.Register(local.NewEssentia(cfg.Essentia))
	r.Register(local.NewMusiCNN(cfg.MusiCNN))
	r.Register(local.NewMERTWith(cfg.MERT))
	muq := cfg.MuQ
	if muq.PromptsDir == "" {
		muq.PromptsDir = cfg.PromptsDir
	}
	r.Register(local.NewMuQWith(muq))
	r.Register(local.NewPANNs(cfg.PANNs))
	r.Register(local.NewBasicPitch(cfg.BasicPitch))
	r.Register(qwen.NewLocal(cfg.QwenLocal, kit, lang, m))

	// external apis
	r.Register(openai.NewAudio(cfg.OpenAI, kit, lang, m))
	r.Register(openai.NewTranscribe(cfg.OpenAI, m))
	r.Register(gemini.New(cfg.Gemini, kit, lang, m))
	r.Register(qwen.New(cfg.Qwen, kit, lang, m))
	r.Register(reccobeats.New(cfg.ReccoBeats, m))
	r.Register(musicbrainz.New(cfg.MusicBrainz, m))
	r.Register(lastfm.New(cfg.LastFM, m))
	r.Register(audd.New(cfg.AudD, m))
	r.Register(acrcloud.New(cfg.ACRCloud, m))

	var lyricsPrompt *openai.Prompt
	var lyricsSchema *schema.Schema
	if cfg.OpenAI.Enabled && cfg.OpenAI.LyricsEnabled {
		lyricsPrompt, err = openai.LoadPrompt(filepath.Join(cfg.PromptsDir, "lyrics_recognition.md"))
		if err != nil {
			return err
		}
		lyricsSchema, err = schema.Load(filepath.Join(cfg.SchemasDir, "lyrics_recognition.json"))
		if err != nil {
			return err
		}
	}
	r.Register(openai.NewLyrics(cfg.OpenAI, lyricsPrompt, lyricsSchema, m))

	// documented only under contract: always unavailable
	r.Register(providers.NewCyanite(cfg.Cyanite))
	r.Register(providers.NewBridge(cfg.Bridge))
	r.Register(providers.NewMusiMap(cfg.MusiMap))
	r.Register(providers.NewAIMS(cfg.AIMS))
	r.Register(providers.NewMusicAtlas(cfg.MusicAtlas))
	r.Register(providers.NewTrackTag(cfg.TrackTag))

	// the report and its embeddings
	if a.summary != nil {
		r.Register(a.summary)
	} else {
		r.Register(disabledSummary{})
	}
	r.Register(openai.NewEmbeddings(cfg.OpenAI, agg, m))

	return nil
}

// start checks the tools, cleans the temp folder and connects to NATS.
func (a *app) start(ctx context.Context) error {
	cfg := a.cfg

	err := a.tools.Check(ctx)
	if err != nil {
		return err
	}

	err = os.MkdirAll(cfg.TempDir, 0o700)
	if err != nil {
		return fmt.Errorf("TEMP_DIR %s: %w", cfg.TempDir, err)
	}

	if n := a.pipeline.Cleanup(cfg.TempTTL); n > 0 {
		a.log.Info("air: removed stale job folders", "count", n)
	}

	cons, err := airnats.Open(ctx, cfg.NATS, cfg.WorkerID, cfg.ProgressEnabled, a.log, a.metrics)
	if err != nil {
		return err
	}
	a.nats = cons
	a.runner.Store = cons.Store()

	for name, err := range a.registry.Check() {
		if err != nil {
			a.log.Info("air: provider not ready", "provider", name, "reason", err.Error())
		}
	}

	a.log.Info("air: started",
		"version", cfg.AppVersion, "env", cfg.AppEnv, "worker_id", cfg.WorkerID,
		"nats_in", cfg.NATS.In, "nats_complete", cfg.NATS.ResultComplete, "consumer", cfg.NATS.Consumer,
		"workers", cfg.Workers, "profile", cfg.DefaultProfile, "max_cost", cfg.MaxCost,
		"providers", strings.Join(a.registry.Enabled(), ","), "health_port", cfg.HealthPort, "page_port", cfg.Port, "grpc_port", cfg.GRPC.Port)

	return nil
}

// serve starts the health server, the consumer and the temp janitor.
func (a *app) serve(ctx context.Context) {
	cfg := a.cfg

	srv := &health.Server{
		Probes: map[string]health.Probe{
			"ffmpeg": a.tools,
			"nats":   a.nats,
			"temp":   health.ProbeFunc(a.tempWritable),
		},
		Providers: func(ctx context.Context) any { return a.registry.Health(ctx) },
	}
	if cfg.MetricsEnabled {
		srv.Metrics = a.metrics
	}

	lis, err := net.Listen("tcp", ":"+strconv.Itoa(cfg.HealthPort))
	if err != nil {
		a.errc <- fmt.Errorf("health: listen :%d: %w", cfg.HealthPort, err)
	} else {
		a.wg.Add(1)
		go func() {
			defer a.wg.Done()
			err := srv.Serve(ctx, lis, 5*time.Second)
			switch {
			case err != nil:
				a.errc <- fmt.Errorf("health: %w", err)
			case ctx.Err() == nil:
				a.errc <- errors.New("health: stopped")
			}
		}()
	}

	a.wg.Add(2)
	go func() {
		defer a.wg.Done()
		a.nats.Run(ctx, a.pipeline, cfg.Workers, cfg.Timeout, cfg.ShutdownTimeout)
	}()
	go a.janitor(ctx)

	if cfg.Port > 0 {
		a.page(ctx)
	}

	if cfg.GRPC.Enabled() {
		a.rpc(ctx)
	}
}

// page starts the check page on PORT.
func (a *app) page(ctx context.Context) {
	cfg := a.cfg

	if cfg.Pass == "" {
		a.log.Warn("air: the check page has no password (PASS): anyone who reaches the port can analyze tracks and spend the budget", "port", cfg.Port)
	}

	srv := &web.Server{
		Pipeline:   a.pipeline,
		TempDir:    cfg.TempDir,
		MaxSize:    cfg.DownloadMaxSize,
		Pass:       cfg.Pass,
		Jobs:       cfg.WebJobs,
		JobTimeout: cfg.Timeout,
		Info:       a.pageInfo,
		Log:        a.log,
	}

	lis, err := net.Listen("tcp", ":"+strconv.Itoa(cfg.Port))
	if err != nil {
		a.errc <- fmt.Errorf("page: listen :%d: %w", cfg.Port, err)
		return
	}

	a.log.Info("air: check page", "url", "http://localhost:"+strconv.Itoa(cfg.Port), "password", cfg.Pass != "")

	a.wg.Add(1)
	go func() {
		defer a.wg.Done()
		err := srv.Serve(ctx, lis)
		switch {
		case err != nil:
			a.errc <- fmt.Errorf("page: %w", err)
		case ctx.Err() == nil:
			a.errc <- errors.New("page: stopped")
		}
	}()
}

// rpc starts the gRPC server on GRPC_PORT.
func (a *app) rpc(ctx context.Context) {
	cfg := a.cfg

	srv := &airgrpc.Server{
		DisableProgress: !cfg.ProgressEnabled,
		Pipeline:        a.pipeline,
		Token:           cfg.GRPC.Token,
		Jobs:            cfg.GRPC.Jobs,
		JobTimeout:      cfg.Timeout,
		Log:             a.log,
	}

	lis, err := net.Listen("tcp", ":"+strconv.Itoa(cfg.GRPC.Port))
	if err != nil {
		a.errc <- fmt.Errorf("grpc: listen :%d: %w", cfg.GRPC.Port, err)
		return
	}

	a.log.Info("air: grpc server", "port", cfg.GRPC.Port, "jobs", cfg.GRPC.Jobs)

	a.wg.Add(1)
	go a.rpcServe(ctx, srv, lis)
}

// rpcServe runs the gRPC server until ctx ends; a failure or an early
// stop goes to errc.
func (a *app) rpcServe(ctx context.Context, srv *airgrpc.Server, lis net.Listener) {
	defer a.wg.Done()

	err := srv.Serve(ctx, lis, a.cfg.ShutdownTimeout)
	switch {
	case err != nil:
		a.errc <- fmt.Errorf("grpc: %w", err)
	case ctx.Err() == nil:
		a.errc <- errors.New("grpc: stopped")
	}
}

// pageOrder is the order of the profiles on the page.
var pageOrder = []string{"technical", "basic", "local", "standard", "advanced", "full"}

// pageInfo is what the check page shows about this instance.
func (a *app) pageInfo() web.Info {
	info := web.Info{
		Env:       a.cfg.AppEnv,
		Version:   a.cfg.AppVersion,
		Profile:   a.cfg.DefaultProfile,
		Profiles:  []string{},
		Providers: a.registry.Enabled(),
	}

	// the profiles a page check may use: not the ones that need a provider list
	var rest []string
	for name, p := range a.profiles.Profiles {
		if p.FromJob || slices.Contains(pageOrder, name) {
			continue
		}
		rest = append(rest, name)
	}
	sort.Strings(rest)

	for _, name := range append(slices.Clone(pageOrder), rest...) {
		if p, ok := a.profiles.Get(name); ok && !p.FromJob {
			info.Profiles = append(info.Profiles, name)
		}
	}

	return info
}

// janitor removes stale job folders every TEMP_TTL / 4.
func (a *app) janitor(ctx context.Context) {
	defer a.wg.Done()

	t := time.NewTicker(max(time.Minute, a.cfg.TempTTL/4))
	defer t.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if n := a.pipeline.Cleanup(a.cfg.TempTTL); n > 0 {
				a.log.Info("air: removed stale job folders", "count", n)
			}
		}
	}
}

// tempWritable checks the temp folder.
func (a *app) tempWritable(ctx context.Context) error {
	f, err := os.CreateTemp(a.cfg.TempDir, ".ready-")
	if err != nil {
		return err
	}
	f.Close()

	return os.Remove(f.Name())
}

// providers prints the provider states (no secrets) and exits.
func (a *app) providers() int {
	err := a.configure()
	if err != nil {
		fmt.Fprintf(os.Stderr, "air: %s\n", err)
		return 1
	}

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	enc.Encode(a.registry.Health(ctx))

	return 0
}

// health asks /health of the local health server; the exit code.
func (a *app) health() int {
	port := firstNonEmpty(os.Getenv("HEALTH_PORT"), strconv.Itoa(config.Defaults().HealthPort))

	client := &http.Client{Timeout: 3 * time.Second}
	resp, err := client.Get("http://127.0.0.1:" + port + "/health")
	if err != nil {
		fmt.Fprintln(os.Stderr, "air health:", err)
		return 1
	}
	resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		fmt.Fprintln(os.Stderr, "air health: status", resp.StatusCode)
		return 1
	}

	return 0
}

// version is AIR_VERSION of the image, dev otherwise.
func version() string {
	return firstNonEmpty(os.Getenv("AIR_VERSION"), "dev")
}

// firstNonEmpty of the values.
func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}

	return ""
}

// exists reports a file.
func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// vocabulary reads the tag labels of prompts/<kind>.json: the internal
// dictionaries the summary normalizes to. A missing file is skipped.
func vocabulary(dir string) map[string][]string {
	out := map[string][]string{}

	for _, kind := range []string{"genres", "moods", "instruments", "vocals", "activities", "eras"} {
		data, err := os.ReadFile(filepath.Join(dir, kind+".json"))
		if err != nil {
			continue
		}

		var file struct {
			Labels []struct {
				Label string `json:"label"`
			} `json:"labels"`
		}
		if json.Unmarshal(data, &file) != nil {
			continue
		}

		for _, l := range file.Labels {
			if l.Label != "" {
				out[kind] = append(out[kind], l.Label)
			}
		}
	}

	return out
}

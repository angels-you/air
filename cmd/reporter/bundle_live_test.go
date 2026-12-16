//go:build runpod_live

package main

import (
	"context"
	"crypto/sha256"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/config"
	"github.com/angels-you/air/internal/downloader"
	"github.com/angels-you/air/internal/metrics"
	"github.com/angels-you/air/models"
)

// TestLiveBundle runs the real reporter only for files explicitly selected for a paid test.
func TestLiveBundle(t *testing.T) {
	files := filepath.SplitList(os.Getenv("AIR_BUNDLE_TEST_FILES"))
	if len(files) == 0 {
		t.Skip("set AIR_BUNDLE_TEST_FILES to approved paths relative to AIR")
	}
	t.Chdir("../..")
	cfg := config.Defaults()
	cfg.ConfigDir, cfg.SchemasDir, cfg.PromptsDir = "config", "schemas", "prompts"
	cfg.TempDir = t.TempDir()
	cfg.Runpod.Enabled = true
	cfg.Runpod.BundleEndpoint = os.Getenv("RUNPOD_BUNDLE_ENDPOINT")
	cfg.Runpod.API = os.Getenv("RUNPOD_API")
	cfg.Runpod.BundleWait = 2 * time.Second
	cfg.Runpod.Timeout = 8 * time.Minute
	if _, err := cfg.Runpod.BundleConfig(); err != nil {
		t.Fatal(err)
	}
	a := &app{cfg: cfg, log: slog.New(slog.DiscardHandler), metrics: &metrics.Metrics{}, tools: &audio.Tools{FFmpeg: "ffmpeg", FFprobe: "ffprobe"}}
	if err := a.build(); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 9*time.Minute)
	defer cancel()
	done := make(chan *models.Result, len(files))
	for i, path := range files {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		info := downloader.Info{Size: int64(len(data)), SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
		j := &models.Job{JobID: fmt.Sprintf("air-test-%d", i), Options: models.DefaultOptions()}
		j.Options.Profile = models.RunpodBundle
		j.Options.MaxCost = 0.01
		j.Options.Debug = true
		go a.runBundleTest(ctx, j, path, info, done)
	}
	for range files {
		res := <-done
		state := res.Providers[models.RunpodBundle]
		if res.Status != models.StatusComplete || state == nil || state.Status != models.StatusComplete {
			source, err := res.FirstError()
			t.Errorf("report %s provider %s error %v", res.Status, source, err)
			continue
		}
		if len(res.Providers) != 3 || res.Providers[models.StructureMath] == nil || res.Providers[models.StructureMath].Status != models.StatusComplete ||
			res.Usage.Requests != 1 || res.Cost.Total != 0.01 || state.Tags.Empty() ||
			len(res.Embeddings) == 0 || res.Music == nil || res.Music.BPM == nil || len(res.Music.Stems) != 4 ||
			len(res.Structure) == 0 || res.Technical == nil || res.Debug == nil {
			t.Error("incomplete report or duplicate charge")
			continue
		}
		r := res.Debug.Providers[models.RunpodBundle]
		words := 0
		if res.Lyrics != nil {
			words = len(strings.Fields(res.Lyrics.Text))
		}
		t.Logf("%s GPU %v wall %d ms GPU %.3f s BPM %.0f sections %d words %d", res.JobID, r.Data["accelerator"], res.ElapsedMS, res.Usage.GPUSeconds, *res.Music.BPM, len(res.Structure), words)
	}
}

// runBundleTest submits one job through the normal AIR file pipeline.
func (a *app) runBundleTest(ctx context.Context, j *models.Job, path string, info downloader.Info, done chan<- *models.Result) {
	done <- a.pipeline.ProcessFile(ctx, j, path, info, nil)
}

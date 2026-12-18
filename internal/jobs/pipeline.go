// Package jobs runs one AIR job from the message to the report: check,
// download once, hash, probe, plan, run the providers under the budget
// and the deadlines, aggregate, assemble the report, clean up.
package jobs

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"strings"
	"sync"
	"time"

	"github.com/angels-you/air/internal/aggregate"
	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/downloader"
	"github.com/angels-you/air/internal/embeddings"
	"github.com/angels-you/air/internal/metrics"
	airnats "github.com/angels-you/air/internal/nats"
	"github.com/angels-you/air/internal/pricing"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/providers/openai"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
)

// Settings of the pipeline (from the config).
type Settings struct {
	AppVersion       string
	DownloadTimeout  time.Duration // 0: the job timeout only
	TempDir          string
	DefaultProfile   string
	Language         string
	MaxCost          float64 // USD per job, 0: no limit
	AudioMaxDuration float64 // seconds
	AudioMinDuration float64 // seconds
	Normalize        bool    // L2 normalization of the embeddings
	InlineEmbeddings int     // bytes; larger embeddings send the report through the object store
	MaxSimilarTracks int
	MaxSimArtists    int
}

// Pipeline is safe for concurrent jobs.
type Pipeline struct {
	Settings   Settings
	Registry   *providers.Registry
	Runner     *providers.Runner
	Tools      *audio.Tools
	Downloader *downloader.Downloader
	JobSchema  *schema.Schema   // nil: rules in Go only
	Summary    *openai.Summary  // nil: no summary provider registered
	Metrics    *metrics.Metrics // nil: none
	Log        *slog.Logger

	active sync.Map // job folder → struct{}
}

// Process runs one delivery (nats.Processor). It never panics and
// always returns a report.
func (a *Pipeline) Process(ctx context.Context, d *airnats.Delivery) *models.Result {
	fetch := func(ctx context.Context, dir string) (string, downloader.Info, error) {
		original := filepath.Join(dir, "original")
		info, err := a.download(ctx, d.Job.URL, original)
		if err == nil && a.Metrics != nil {
			a.Metrics.Downloaded(info.Size)
		}
		return original, info, err
	}

	return a.run(ctx, d.Job, d.Raw, d.Attempt, d.Progress, d.Part, fetch, false)
}

// ProcessFile runs a job on a file already on disk (the check page):
// no download, the same plan, providers, budget and report. The caller
// owns path and removes it; info holds its size and sha256. It never
// panics and always returns a report.
func (a *Pipeline) ProcessFile(ctx context.Context, j *models.Job, path string, info downloader.Info, progress func(models.Progress)) *models.Result {
	fetch := func(context.Context, string) (string, downloader.Info, error) {
		return path, info, nil
	}

	return a.run(ctx, j, nil, 1, progress, nil, fetch, true)
}

// fetcher puts the source of a job in the job folder: its path and info.
type fetcher func(ctx context.Context, dir string) (string, downloader.Info, error)

// run is one job from the checks to the report; local: a file on disk,
// no url. part, when set, gets every part of the report as soon as the
// providers it is made of have ended; the parts not sent then are in the
// report.
func (a *Pipeline) run(ctx context.Context, j *models.Job, raw []byte, attempt int, progress func(models.Progress), part func(*models.Message), fetch fetcher, local bool) (res *models.Result) {
	started := time.Now()

	res = newResult(j, started)
	log := a.Log.With("job_id", j.JobID, "attempt", attempt)
	pr := newProgress(progress)

	if a.Metrics != nil {
		a.Metrics.Started()
	}

	defer func() {
		if p := recover(); p != nil {
			log.Error("job: panic", "panic", fmt.Sprint(p), "stack", string(debug.Stack()))
			res.Status = models.StatusFailed
			res.Errors = append(res.Errors, models.NewError(models.CodeInternal, "internal error", false, nil))
		}

		finish(res, started)
		pr.send(string(res.Status), 100, nil)

		if a.Metrics != nil {
			code := ""
			if _, e := res.FirstError(); res.Status == models.StatusFailed && e != nil {
				code = e.Code
			}
			a.Metrics.Finished(res.Status, code, time.Since(started))
		}

		log.Info("job: done", "status", res.Status, "profile", res.Profile, "elapsed_ms", res.ElapsedMS, "cost_usd", res.Cost.Total)
	}()

	pr.send("received", 1, nil)

	err := a.validate(j, raw, local)
	if err != nil {
		return fail(res, err)
	}

	plan, err := a.Registry.Plan(j, a.Settings.DefaultProfile)
	if err != nil {
		return fail(res, models.NewError(models.CodeInvalidJob, err.Error(), false, nil))
	}

	res.Profile = plan.Profile
	res.Warnings = append(res.Warnings, plan.Warnings...)
	if j.Options.Raw && !j.Options.Debug {
		res.Warnings = append(res.Warnings, "options.raw needs options.debug: raw provider answers are published only in the debug block")
	}

	req := &providers.Request{
		Job: j, Options: j.Options, Profile: plan.Profile, Language: a.language(j),
		Results: providers.NewResults(), Log: log,
	}
	if !plan.WaveformOnly {
		dir, err := a.folder(j.JobID)
		if err != nil {
			return fail(res, models.NewError(models.CodeInternal, "cannot make the job folder", true, err))
		}
		defer a.remove(dir, log)

		// download once
		pr.send("downloading", 3, nil)
		original, info, err := fetch(ctx, dir)
		if err != nil {
			res.Retryable = models.AsError(err).Retryable
			return fail(res, err)
		}

		if j.Size > 0 && j.Size != info.Size {
			res.Warnings = append(res.Warnings, fmt.Sprintf("the job size is %d bytes, the downloaded file has %d", j.Size, info.Size))
		}

		// the real format, never the extension or the mime of the job
		pr.send("preparing", 8, nil)
		probe, err := a.Tools.Probe(ctx, original)
		if err != nil {
			return fail(res, models.NewError(models.CodeInvalidAudio, "the file is not readable audio", false, err))
		}

		if perr := a.limits(probe, j); perr != nil {
			return fail(res, perr)
		}

		if a.Metrics != nil {
			a.Metrics.Audio(probe.Duration)
		}

		req.Probe, req.Original, req.Dir = probe, original, dir
		req.SHA256, req.Size = info.SHA256, info.Size
		req.Prep = &audio.Preparer{Tools: a.Tools, Original: original, Probe: probe, Dir: dir, Context: ctx}
	} else if plan.Has(models.StructureGPT) {
		// Bind paid retries to both the peaks and their time scale.
		h := sha256.New()
		fmt.Fprintf(h, "%g:", req.Duration())
		h.Write(j.Waveform)
		req.SHA256 = hex.EncodeToString(h.Sum(nil))
	}
	req.IdempotencyKey = idempotencyKey(j.JobID, req.SHA256)

	budget := &pricing.Budget{Limit: a.budget(j)}

	// the parts of the report go out as their providers end
	var parts *feed
	if part != nil {
		parts = newFeed(
			func() map[string]bool {
				_, final := partStates(j.Options, plan, req.Results)
				return final
			},
			func() *models.Result {
				snap := newResult(j, started)
				snap.Profile = plan.Profile
				a.assemble(snap, j, req, plan, req.Results, budget)
				finish(snap, started)
				return snap
			},
			part, log,
		)
		req.Changed = parts.signal
	}

	results := a.Runner.Run(ctx, req, plan, budget, deadlines(ctx, started), pr.runner())
	parts.stop()

	pr.send("publishing", 97, nil)
	a.assemble(res, j, req, plan, results, budget)

	return res
}

// download fetches the source once under DOWNLOAD_TIMEOUT.
func (a *Pipeline) download(ctx context.Context, url, dst string) (downloader.Info, error) {
	if a.Settings.DownloadTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, a.Settings.DownloadTimeout)
		defer cancel()
	}

	return a.Downloader.Download(ctx, url, dst)
}

// validate checks the job against schemas/job.json and the rules.
// A local job (a file on disk) has no url.
func (a *Pipeline) validate(j *models.Job, raw []byte, local bool) error {
	if a.JobSchema != nil && len(raw) > 0 {
		err := a.JobSchema.ValidateJSON(raw)
		if err != nil {
			return models.NewError(models.CodeInvalidJob, "the job does not match schemas/job.json: "+err.Error(), false, nil)
		}
	}

	return rules(j, !local)
}

// idPattern is a job id that may name a folder as is.
var idPattern = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// Validate checks the rules of a job.
func Validate(j *models.Job) error {
	return rules(j, true)
}

// rules of a job; url says whether it needs a url.
func rules(j *models.Job, url bool) error {
	var problems []string

	if strings.TrimSpace(j.JobID) == "" || len(j.JobID) > 256 {
		problems = append(problems, "job_id is required (at most 256 characters)")
	}

	if url && strings.TrimSpace(j.URL) == "" && !j.WaveformOnly() {
		problems = append(problems, "url is required")
	}

	if j.Size < 0 {
		problems = append(problems, "size must not be negative")
	}

	if !models.ValidID(j.ID) {
		problems = append(problems, "id must be an integer or a string of at most 256 bytes")
	}

	o := j.Options
	if o.MaxCost < 0 {
		problems = append(problems, "options.max_cost must not be negative")
	}

	if len(o.Providers) > 64 || len(o.Exclude) > 64 {
		problems = append(problems, "options.providers and options.exclude hold at most 64 names")
	}

	if len(o.Language) > 8 {
		problems = append(problems, "options.language must be a language code")
	}

	if len(j.Meta) > 64<<10 {
		problems = append(problems, "meta is larger than 64 KiB")
	}

	if len(problems) > 0 {
		return models.NewError(models.CodeInvalidJob, strings.Join(problems, "; "), false, nil)
	}

	return nil
}

// limits checks the probed audio.
func (a *Pipeline) limits(p *audio.Probe, j *models.Job) error {
	switch {
	case p.Duration <= 0:
		return models.NewError(models.CodeInvalidAudio, "the audio has no duration", false, nil)
	case a.Settings.AudioMaxDuration > 0 && p.Duration > a.Settings.AudioMaxDuration:
		return models.NewError(models.CodeTooLong, fmt.Sprintf("the audio lasts %.0f s, at most %.0f s", p.Duration, a.Settings.AudioMaxDuration), false, nil)
	case p.Duration < a.Settings.AudioMinDuration:
		return models.NewError(models.CodeTooShort, fmt.Sprintf("the audio lasts %.2f s, at least %.2f s", p.Duration, a.Settings.AudioMinDuration), false, nil)
	case p.Channels <= 0 || p.SampleRate <= 0:
		return models.NewError(models.CodeInvalidAudio, "the file has no audio stream", false, nil)
	}

	return nil
}

// language of the descriptions.
func (a *Pipeline) language(j *models.Job) string {
	if j.Options.Language != "" {
		return j.Options.Language
	}

	return a.Settings.Language
}

// budget of a job: options.max_cost may lower REPORT_MAX_COST, never raise it.
func (a *Pipeline) budget(j *models.Job) float64 {
	limit := a.Settings.MaxCost
	if j.Options.MaxCost > 0 && (limit <= 0 || j.Options.MaxCost < limit) {
		limit = j.Options.MaxCost
	}

	return limit
}

// idempotencyKey of the paid requests of a job and a file: the same on
// every delivery, for the providers that honour one.
func idempotencyKey(jobID, sha string) string {
	h := sha256.Sum256([]byte(jobID + "\x00" + sha))
	return "air-" + hex.EncodeToString(h[:16])
}

// deadlines split the job time: the analyzers end first so the summary
// and the embeddings always get their share.
func deadlines(ctx context.Context, started time.Time) providers.Deadlines {
	end, ok := ctx.Deadline()
	if !ok {
		end = started.Add(15 * time.Minute)
	}

	left := time.Until(end)
	at := func(share float64) time.Time {
		return time.Now().Add(time.Duration(float64(left) * share))
	}

	return providers.Deadlines{Analyze: at(0.65), Aggregate: at(0.9), Embed: at(0.97)}
}

// folder makes the private folder of a job: TEMP_DIR/job-<id>.
func (a *Pipeline) folder(jobID string) (string, error) {
	name := jobID
	if !idPattern.MatchString(name) {
		h := sha256.Sum256([]byte(jobID))
		name = hex.EncodeToString(h[:16])
	}

	err := os.MkdirAll(a.Settings.TempDir, 0o700)
	if err != nil {
		return "", err
	}

	dir, err := os.MkdirTemp(a.Settings.TempDir, "job-"+name+"-")
	if err != nil {
		return "", err
	}

	a.active.Store(dir, struct{}{})
	return dir, nil
}

// remove deletes the folder of a job: audio, derived files, stems.
func (a *Pipeline) remove(dir string, log *slog.Logger) {
	err := os.RemoveAll(dir)
	if err != nil {
		log.Warn("job: temp folder not removed", "error", err.Error())
	}

	a.active.Delete(dir)
}

// Cleanup removes job folders older than ttl that no running job owns:
// the leftovers of a crashed container. It returns the removed count.
func (a *Pipeline) Cleanup(ttl time.Duration) int {
	entries, err := os.ReadDir(a.Settings.TempDir)
	if err != nil {
		return 0
	}

	n := 0
	for _, e := range entries {
		if !e.IsDir() || !strings.HasPrefix(e.Name(), "job-") {
			continue
		}

		dir := filepath.Join(a.Settings.TempDir, e.Name())
		if _, running := a.active.Load(dir); running {
			continue
		}

		info, err := e.Info()
		if err != nil || time.Since(info.ModTime()) < ttl {
			continue
		}

		if os.RemoveAll(dir) == nil {
			n++
		}
	}

	return n
}

// newResult is an empty report with every block present.
func newResult(j *models.Job, started time.Time) *models.Result {
	return &models.Result{
		SchemaVersion:  models.SchemaVersion,
		JobID:          j.JobID,
		ID:             j.ID,
		UID:            j.UID,
		Status:         models.StatusFailed,
		Profile:        j.Options.Profile,
		Created:        j.Created,
		Started:        started.Unix(),
		Structure:      []models.Section{},
		SimilarArtists: []models.SimilarArtist{},
		SimilarTracks:  []models.SimilarTrack{},
		Embeddings:     []models.Embedding{},
		Fingerprints:   []models.Fingerprint{},
		Recognition:    []*models.Recognition{},
		Metadata:       map[string]any{},
		Provenance:     map[string]models.Provenance{},
		Providers:      map[string]*models.ProviderState{},
		Cost:           models.CostReport{Currency: "USD", Estimated: true, Providers: map[string]float64{}},
		Warnings:       []string{},
		Errors:         []*models.ProviderError{},
		Meta:           j.Meta,
	}
}

// fail ends a report with a job level error.
func fail(res *models.Result, err error) *models.Result {
	res.Status = models.StatusFailed
	res.Errors = append(res.Errors, models.AsError(err))

	return res
}

// finish sets the times.
func finish(res *models.Result, started time.Time) {
	now := time.Now()
	res.Finished = now.Unix()
	res.ElapsedMS = now.Sub(started).Milliseconds()
}

// assemble builds the report from the provider results.
func (a *Pipeline) assemble(res *models.Result, j *models.Job, req *providers.Request, plan *providers.Plan, results *providers.Results, budget *pricing.Budget) {
	all := results.All()

	var summary *models.Summary
	sr := results.Useful(providers.OpenAISummary)
	if sr != nil && sr.Out != nil {
		summary = sr.Out.Summary
	}

	o := j.Options
	rep := aggregate.Build(j, all, summary, aggregate.Options{
		SHA256:            req.SHA256,
		MaxSimilarTracks:  a.Settings.MaxSimilarTracks,
		MaxSimilarArtists: a.Settings.MaxSimArtists,
		Normalize:         a.Settings.Normalize,
		WantLyrics:        o.Lyrics,
		WantStructure:     o.Structure,
		WantArtists:       o.SimilarArtists,
		WantTracks:        o.SimilarTracks,
		WantAudioEmbed:    o.AudioEmbeddings,
		WantTextEmbed:     o.TextEmbeddings,
		WantFingerprint:   o.Fingerprint,
	})

	res.Technical = rep.Technical
	res.Music = rep.Music
	res.Summary = published(summary)
	res.Lyrics = rep.Lyrics
	set(&res.Recognition, rep.Recognition)
	res.Warnings = append(res.Warnings, rep.Warnings...)

	set(&res.Structure, rep.Structure)
	set(&res.SimilarArtists, rep.SimilarArtists)
	set(&res.SimilarTracks, rep.SimilarTracks)
	set(&res.Fingerprints, rep.Fingerprints)

	if rep.Metadata != nil {
		res.Metadata = rep.Metadata
	}
	for k, v := range rep.Provenance {
		res.Provenance[k] = v
	}

	a.embeddings(res, rep.Embeddings)

	// providers, cost and usage
	for name, r := range all {
		res.Providers[name] = r.State()

		if r.Cost != nil {
			res.Cost.Providers[name] = r.Cost.Amount
			res.Cost.Total += r.Cost.Amount
		} else if r.Status.Useful() {
			res.Cost.Providers[name] = 0
		}

		if !r.Reused {
			res.Usage.Add(r.Usage)
		}
	}
	res.Cost.Total = round6(res.Cost.Total)
	if budget.Limit > 0 {
		limit := budget.Limit
		res.Cost.Budget = &limit
	}

	if sr != nil {
		res.Report = a.reportInfo(sr, req.Language)
	}

	res.Status = status(plan, results)
	res.Parts, _ = partStates(o, plan, results)

	if o.Debug {
		res.Debug = &models.Debug{
			Providers:          all,
			BPMCandidates:      rep.BPMCandidates,
			KeyReadings:        rep.KeyReadings,
			FeatureReadings:    rep.FeatureReadings,
			LyricsAlternatives: rep.LyricsAlternatives,
			Analyzed:           rep.Analyzed,
		}
	}
}

// published is the summary of the report: a copy without what the
// aggregation merged into the similar_* and lyrics blocks.
func published(s *models.Summary) *models.Summary {
	if s == nil {
		return nil
	}

	c := *s
	c.Title, c.SimilarArtists, c.SimilarTracks, c.Lyrics = "", nil, nil, nil

	return &c
}

// embeddings validates every vector (length, NaN, Infinity), normalizes
// when asked and drops the invalid ones with a warning; never cut.
func (a *Pipeline) embeddings(res *models.Result, list []models.Embedding) {
	for _, e := range list {
		err := embeddings.Prepare(&e, a.Settings.Normalize)
		if err != nil {
			res.Warnings = append(res.Warnings, fmt.Sprintf("embedding %s of %s dropped: %v", e.Type, e.Provider, err))
			continue
		}

		res.Embeddings = append(res.Embeddings, e)
	}

	if a.Settings.InlineEmbeddings > 0 && embeddings.Size(res.Embeddings) > a.Settings.InlineEmbeddings {
		res.Large = true
	}
}

// reportInfo names the prompt, schema and model of the summary.
func (a *Pipeline) reportInfo(sr *models.ProviderResult, language string) *models.ReportInfo {
	info := &models.ReportInfo{Model: sr.Model, Language: language, AppVersion: a.Settings.AppVersion}

	if a.Summary != nil {
		p, sv, ssha := a.Summary.PromptInfo()
		info.SchemaVersion, info.SchemaSHA256 = sv, ssha
		if p != nil {
			info.PromptVersion, info.PromptSHA256 = p.Version, p.SHA256
		}
	}

	if id, ok := sr.Data["response_id"].(string); ok {
		info.ResponseID = id
	}

	return info
}

// status of the job:
//
//	failed    missing FFmpeg result, or no sections in a waveform-only job
//	partial   a planned provider failed or timed out, or the summary of a
//	          music report is missing
//	complete  every required stage and every available asked provider ended
func status(plan *providers.Plan, results *providers.Results) models.Status {
	if plan.WaveformOnly {
		if len(results.Sections()) == 0 {
			return models.StatusFailed
		}
	} else if results.Useful(providers.FFmpeg) == nil {
		return models.StatusFailed
	}

	if plan.Summary && results.Useful(providers.OpenAISummary) == nil {
		return models.StatusPartial
	}

	for _, p := range plan.Run {
		r := results.Get(p.Provider.Name())
		if r == nil {
			return models.StatusPartial
		}

		switch r.Status {
		case models.StatusFailed, models.StatusTimeout, models.StatusPartial:
			return models.StatusPartial
		}
	}

	return models.StatusComplete
}

// set replaces an empty list.
func set[T any](dst *[]T, src []T) {
	if len(src) > 0 {
		*dst = src
	}
}

// round6 rounds money to a millionth.
func round6(v float64) float64 {
	return float64(int64(v*1e6+0.5)) / 1e6
}

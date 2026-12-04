// Package metrics keeps the AIR counters in memory and writes them in the
// Prometheus text format (GET /metrics of the health server). Labels are
// bounded: provider, status, error code, http status class; never a job,
// track or artist.
//
//	reporter_jobs_total{status}                        finished jobs by status
//	reporter_jobs_failed_total{code}                   job level failures by code
//	reporter_jobs_partial_total                        partial jobs
//	reporter_jobs_redelivered_total                    deliveries after the first
//	reporter_jobs_republished_total                    stored results sent again without analysis
//	reporter_jobs_duration_seconds                     histogram of whole jobs
//	reporter_active_jobs                               jobs running now
//	reporter_provider_requests_total{provider,status}  provider results by status
//	reporter_provider_errors_total{provider,code}      provider failures by code
//	reporter_provider_duration_seconds{provider}       histogram of provider runs
//	reporter_provider_cost_usd_total{provider}         estimated cost
//	reporter_provider_http_total{provider,class}       http answers by class (2xx, 4xx, 429, 5xx)
//	reporter_provider_retries_total{provider}          http retries
//	reporter_download_bytes_total                      downloaded bytes
//	reporter_audio_seconds_total                       analyzed track seconds
//	reporter_input_tokens_total{provider}              input tokens
//	reporter_output_tokens_total{provider}             output tokens
//	reporter_budget_exceeded_total{provider}           providers skipped by the budget
package metrics

import (
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/angels-you/air/models"
)

// Metrics are the counters; safe for concurrent use; the zero value works.
type Metrics struct {
	mu      sync.Mutex
	once    sync.Once
	buckets []float64

	jobs        map[string]int64
	jobsFailed  map[string]int64
	partial     int64
	redelivered int64
	republished int64
	active      int64
	jobTime     *histogram

	requests map[[2]string]int64
	errors   map[[2]string]int64
	latency  map[string]*histogram
	cost     map[string]float64
	http     map[[2]string]int64
	retries  map[string]int64
	input    map[string]int64
	output   map[string]int64
	budget   map[string]int64

	downloaded   int64
	audioSeconds float64
}

// histogram is a Prometheus histogram over the bounds of Metrics.
type histogram struct {
	counts []int64 // per bucket, not cumulative; the last is +Inf
	sum    float64
	count  int64
}

// init makes the maps; buckets from 100 ms to 15 minutes.
func (a *Metrics) init() {
	a.buckets = []float64{0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 900}
	a.jobs = map[string]int64{}
	a.jobsFailed = map[string]int64{}
	a.jobTime = a.histogram()
	a.requests = map[[2]string]int64{}
	a.errors = map[[2]string]int64{}
	a.latency = map[string]*histogram{}
	a.cost = map[string]float64{}
	a.http = map[[2]string]int64{}
	a.retries = map[string]int64{}
	a.input = map[string]int64{}
	a.output = map[string]int64{}
	a.budget = map[string]int64{}
}

// lock takes the lock after init.
func (a *Metrics) lock() {
	a.once.Do(a.init)
	a.mu.Lock()
}

// histogram is an empty histogram.
func (a *Metrics) histogram() *histogram {
	return &histogram{counts: make([]int64, len(a.buckets)+1)}
}

// observe adds a value in seconds.
func (a *Metrics) observe(h *histogram, seconds float64) {
	i := sort.SearchFloat64s(a.buckets, seconds)
	h.counts[i]++
	h.sum += seconds
	h.count++
}

// Started counts a running job.
func (a *Metrics) Started() {
	a.lock()
	a.active++
	a.mu.Unlock()
}

// Finished counts a finished job by its status and its job level error code.
func (a *Metrics) Finished(status models.Status, code string, d time.Duration) {
	a.lock()
	defer a.mu.Unlock()

	a.active--
	a.jobs[string(status)]++
	a.observe(a.jobTime, d.Seconds())

	if status == models.StatusPartial {
		a.partial++
	}

	if code != "" {
		a.jobsFailed[code]++
	}
}

// Redelivered counts a delivery after the first.
func (a *Metrics) Redelivered() {
	a.lock()
	a.redelivered++
	a.mu.Unlock()
}

// Republished counts a stored result sent again.
func (a *Metrics) Republished() {
	a.lock()
	a.republished++
	a.mu.Unlock()
}

// Downloaded counts the bytes of a source file.
func (a *Metrics) Downloaded(bytes int64) {
	a.lock()
	a.downloaded += bytes
	a.mu.Unlock()
}

// Audio counts the analyzed track seconds.
func (a *Metrics) Audio(seconds float64) {
	a.lock()
	a.audioSeconds += seconds
	a.mu.Unlock()
}

// ProviderFinished counts a provider result (providers.Observer).
func (a *Metrics) ProviderFinished(r *models.ProviderResult, elapsed time.Duration) {
	if r == nil {
		return
	}

	a.lock()
	defer a.mu.Unlock()

	p := r.Provider
	a.requests[[2]string{p, string(r.Status)}]++

	if r.Error != nil && (r.Status == models.StatusFailed || r.Status == models.StatusTimeout) {
		a.errors[[2]string{p, r.Error.Code}]++
	}

	// skipped, disabled or reused results did not run
	if r.Status.Useful() || r.Status == models.StatusFailed || r.Status == models.StatusTimeout {
		h := a.latency[p]
		if h == nil {
			h = a.histogram()
			a.latency[p] = h
		}
		a.observe(h, elapsed.Seconds())
	}

	if r.Cost != nil && !r.Reused {
		a.cost[p] += r.Cost.Amount
	}

	if r.Usage != nil && !r.Reused {
		a.input[p] += r.Usage.InputTokens
		a.output[p] += r.Usage.OutputTokens
	}
}

// BudgetExceeded counts a provider skipped by the budget (providers.Observer).
func (a *Metrics) BudgetExceeded(provider string) {
	a.lock()
	a.budget[provider]++
	a.mu.Unlock()
}

// Request counts an http answer (providers.HTTPObserver).
func (a *Metrics) Request(provider string, status int) {
	a.lock()
	a.http[[2]string{provider, class(status)}]++
	a.mu.Unlock()
}

// Retried counts an http retry (providers.HTTPObserver).
func (a *Metrics) Retried(provider string) {
	a.lock()
	a.retries[provider]++
	a.mu.Unlock()
}

// class of an http status; 429 apart.
func class(status int) string {
	switch {
	case status == 429:
		return "429"
	case status <= 0:
		return "none"
	}

	return strconv.Itoa(status/100) + "xx"
}

// WritePrometheus writes every metric in the text format.
func (a *Metrics) WritePrometheus(w io.Writer) {
	a.lock()
	defer a.mu.Unlock()

	b := &strings.Builder{}

	head(b, "reporter_jobs_total", "counter", "Finished jobs by status.")
	for _, k := range keys(a.jobs) {
		fmt.Fprintf(b, "reporter_jobs_total{status=%q} %d\n", k, a.jobs[k])
	}

	head(b, "reporter_jobs_failed_total", "counter", "Job level failures by code.")
	for _, k := range keys(a.jobsFailed) {
		fmt.Fprintf(b, "reporter_jobs_failed_total{code=%q} %d\n", k, a.jobsFailed[k])
	}

	scalar(b, "reporter_jobs_partial_total", "counter", "Partial jobs.", a.partial)
	scalar(b, "reporter_jobs_redelivered_total", "counter", "Deliveries after the first.", a.redelivered)
	scalar(b, "reporter_jobs_republished_total", "counter", "Stored results sent again without analysis.", a.republished)
	scalar(b, "reporter_active_jobs", "gauge", "Jobs running now.", a.active)

	head(b, "reporter_jobs_duration_seconds", "histogram", "Duration of whole jobs.")
	a.writeHistogram(b, "reporter_jobs_duration_seconds", "", a.jobTime)

	head(b, "reporter_provider_requests_total", "counter", "Provider results by status.")
	for _, k := range keys2(a.requests) {
		fmt.Fprintf(b, "reporter_provider_requests_total{provider=%q,status=%q} %d\n", k[0], k[1], a.requests[k])
	}

	head(b, "reporter_provider_errors_total", "counter", "Provider failures by code.")
	for _, k := range keys2(a.errors) {
		fmt.Fprintf(b, "reporter_provider_errors_total{provider=%q,code=%q} %d\n", k[0], k[1], a.errors[k])
	}

	head(b, "reporter_provider_duration_seconds", "histogram", "Duration of provider runs.")
	for _, p := range keys(a.latency) {
		a.writeHistogram(b, "reporter_provider_duration_seconds", fmt.Sprintf("provider=%q", p), a.latency[p])
	}

	head(b, "reporter_provider_cost_usd_total", "counter", "Estimated provider cost in USD.")
	for _, p := range keys(a.cost) {
		fmt.Fprintf(b, "reporter_provider_cost_usd_total{provider=%q} %s\n", p, num(a.cost[p]))
	}

	head(b, "reporter_provider_http_total", "counter", "Provider http answers by status class.")
	for _, k := range keys2(a.http) {
		fmt.Fprintf(b, "reporter_provider_http_total{provider=%q,class=%q} %d\n", k[0], k[1], a.http[k])
	}

	labeled(b, "reporter_provider_retries_total", "Provider http retries.", a.retries)

	scalar(b, "reporter_download_bytes_total", "counter", "Downloaded source bytes.", a.downloaded)
	head(b, "reporter_audio_seconds_total", "counter", "Analyzed track seconds.")
	fmt.Fprintf(b, "reporter_audio_seconds_total %s\n", num(a.audioSeconds))

	labeled(b, "reporter_input_tokens_total", "Input tokens by provider.", a.input)
	labeled(b, "reporter_output_tokens_total", "Output tokens by provider.", a.output)
	labeled(b, "reporter_budget_exceeded_total", "Providers skipped by the job budget.", a.budget)

	io.WriteString(w, b.String())
}

// writeHistogram writes the cumulative buckets, the sum and the count.
func (a *Metrics) writeHistogram(b *strings.Builder, name, labels string, h *histogram) {
	sep := ""
	if labels != "" {
		sep = ","
	}

	var cum int64
	for i, le := range a.buckets {
		cum += h.counts[i]
		fmt.Fprintf(b, "%s_bucket{%s%sle=%q} %d\n", name, labels, sep, num(le), cum)
	}
	cum += h.counts[len(a.buckets)]
	fmt.Fprintf(b, "%s_bucket{%s%sle=\"+Inf\"} %d\n", name, labels, sep, cum)

	if labels == "" {
		fmt.Fprintf(b, "%s_sum %s\n%s_count %d\n", name, num(h.sum), name, h.count)
		return
	}

	fmt.Fprintf(b, "%s_sum{%s} %s\n%s_count{%s} %d\n", name, labels, num(h.sum), name, labels, h.count)
}

// head writes HELP and TYPE.
func head(b *strings.Builder, name, kind, help string) {
	fmt.Fprintf(b, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, kind)
}

// scalar writes a metric without labels.
func scalar(b *strings.Builder, name, kind, help string, v int64) {
	head(b, name, kind, help)
	fmt.Fprintf(b, "%s %d\n", name, v)
}

// labeled writes a counter by provider.
func labeled(b *strings.Builder, name, help string, m map[string]int64) {
	head(b, name, "counter", help)
	for _, p := range keys(m) {
		fmt.Fprintf(b, "%s{provider=%q} %d\n", name, p, m[p])
	}
}

// num formats a float without exponent noise.
func num(v float64) string {
	return strconv.FormatFloat(v, 'g', -1, 64)
}

// keys sorted.
func keys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)

	return out
}

// keys2 sorted.
func keys2(m map[[2]string]int64) [][2]string {
	out := make([][2]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i][0] != out[j][0] {
			return out[i][0] < out[j][0]
		}
		return out[i][1] < out[j][1]
	})

	return out
}

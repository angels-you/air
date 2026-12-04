package metrics

import (
	"bytes"
	"strings"
	"testing"
	"time"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

var (
	_ providers.Observer     = (*Metrics)(nil)
	_ providers.HTTPObserver = (*Metrics)(nil)
)

func TestWrite(t *testing.T) {
	var m Metrics

	m.Started()
	m.ProviderFinished(&models.ProviderResult{Provider: "openai_summary", Status: models.StatusComplete,
		Usage: &models.Usage{InputTokens: 100, OutputTokens: 50}, Cost: &models.Cost{Amount: 0.002}}, 2*time.Second)
	m.ProviderFinished(&models.ProviderResult{Provider: "clap", Status: models.StatusFailed,
		Error: models.NewError(models.CodeTimeout, "x", true, nil)}, time.Second)
	m.BudgetExceeded("gemini")
	m.Request("openai_summary", 429)
	m.Retried("openai_summary")
	m.Downloaded(1000)
	m.Audio(215.4)
	m.Finished(models.StatusPartial, "", 14*time.Second)

	var buf bytes.Buffer
	m.WritePrometheus(&buf)
	out := buf.String()

	for _, want := range []string{
		`reporter_jobs_total{status="partial"} 1`,
		`reporter_jobs_partial_total 1`,
		`reporter_active_jobs 0`,
		`reporter_provider_cost_usd_total{provider="openai_summary"} 0.002`,
		`reporter_input_tokens_total{provider="openai_summary"} 100`,
		`reporter_provider_errors_total{provider="clap",code="timeout"} 1`,
		`reporter_budget_exceeded_total{provider="gemini"} 1`,
		`reporter_provider_http_total{provider="openai_summary",class="429"} 1`,
		`reporter_jobs_duration_seconds_bucket{le="30"} 1`,
		`reporter_provider_duration_seconds_count{provider="clap"} 1`,
		`reporter_download_bytes_total 1000`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %s\n%s", want, out)
		}
	}
}

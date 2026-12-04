package main

import (
	"context"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// disabledSummary stands for openai_summary when OPENAI_ENABLED=false:
// the plan still knows the name and every report says why there is no
// summary (status partial for a music report).
type disabledSummary struct{}

// Name of the provider.
func (disabledSummary) Name() string { return providers.OpenAISummary }

// Version of the adapter.
func (disabledSummary) Version() string { return "1.0.0" }

// Enabled never.
func (disabledSummary) Enabled() bool { return false }

// Capabilities of the summary.
func (disabledSummary) Capabilities() []models.Capability {
	return []models.Capability{models.CapabilityDescription}
}

// Info of the summary stage.
func (disabledSummary) Info() providers.Info {
	return providers.Info{Kind: models.KindAPI, Stage: providers.StageAggregate, Required: true, Verified: true}
}

// Analyze is never called for a disabled provider.
func (a disabledSummary) Analyze(ctx context.Context, req *providers.Request) (*models.ProviderResult, error) {
	return providers.Skip(a, models.StatusDisabled, models.CodeProviderDisabled, "OPENAI_ENABLED is false"), nil
}

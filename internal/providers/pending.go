package providers

import (
	"context"

	"github.com/angels-you/air/models"
)

// Pending is the connection point of an integration whose api could not
// be implemented from public, verified documentation (contract only, or
// not yet checked). It registers the provider with its configuration and
// capabilities so the profiles and the policy know it, and always answers
// unavailable: it never sends audio and never fakes a result. Replacing
// it with a real adapter changes nothing else.
type Pending struct {
	ID     string
	On     bool
	Caps   []models.Capability
	Kind   models.Kind
	Reason string // why it is not available
	Docs   string // where the documentation is
}

// Name of the provider.
func (a *Pending) Name() string { return a.ID }

// Version of the adapter.
func (a *Pending) Version() string { return "0.0.0" }

// Enabled by <NAME>_ENABLED.
func (a *Pending) Enabled() bool { return a.On }

// Capabilities of the provider.
func (a *Pending) Capabilities() []models.Capability { return a.Caps }

// Info: an api that would send audio; unverified.
func (a *Pending) Info() Info {
	kind := a.Kind
	if kind == "" {
		kind = models.KindAPI
	}

	return Info{Kind: kind, Stage: StageAnalyze, SendsAudio: true, Verified: false}
}

// Check is always the reason.
func (a *Pending) Check() error {
	return models.NewError(models.CodeNotImplemented, a.message(), false, nil)
}

// Analyze is always unavailable.
func (a *Pending) Analyze(ctx context.Context, req *Request) (*models.ProviderResult, error) {
	return Skip(a, models.StatusUnavailable, models.CodeNotImplemented, a.message()), nil
}

// message is the reason with the documentation.
func (a *Pending) message() string {
	m := a.Reason
	if a.Docs != "" {
		m += " (" + a.Docs + ")"
	}

	return m
}

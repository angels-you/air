package providers

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/angels-you/air/models"
)

// Policy is the privacy and licensing record of one provider, set by an
// administrator after checking the terms (config/providers.json). AIR
// never treats a flag as confirmed by itself: everything absent is false.
type Policy struct {
	Enabled                 bool    `json:"enabled"` // kill switch: false refuses the provider whatever the env says
	CommercialAllowed       bool    `json:"commercial_allowed"`
	NoTraining              bool    `json:"no_training"`
	UnreleasedAllowed       bool    `json:"unreleased_allowed"`
	RetentionDays           *int    `json:"retention_days"`
	RemoteDeletionSupported bool    `json:"remote_deletion_supported"`
	RawAllowed              bool    `json:"raw_allowed"` // raw responses may go into the report
	License                 string  `json:"license"`
	ModelLicense            string  `json:"model_license"`
	WeightsLicense          string  `json:"weights_license"`
	TermsURL                string  `json:"terms_url"`
	VerifiedAt              *string `json:"verified_at"` // YYYY-MM-DD of the last check
	VerifiedBy              string  `json:"verified_by"`
	Notes                   string  `json:"notes"`
}

// Policies are config/providers.json.
type Policies struct {
	Version   string            `json:"version"`
	Providers map[string]Policy `json:"providers"`
}

// LoadPolicies reads the file; a missing file is an empty set (every
// provider refused in commercial mode).
func LoadPolicies(path string) (*Policies, error) {
	p := &Policies{Providers: map[string]Policy{}}
	if path == "" {
		return p, nil
	}

	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return p, nil
	}
	if err != nil {
		return nil, fmt.Errorf("providers policy: %w", err)
	}

	err = json.Unmarshal(data, p)
	if err != nil {
		return nil, fmt.Errorf("providers policy: %s: %w", path, err)
	}

	if p.Providers == nil {
		p.Providers = map[string]Policy{}
	}

	for name, pol := range p.Providers {
		if pol.VerifiedAt == nil {
			continue
		}

		_, err := time.Parse("2006-01-02", *pol.VerifiedAt)
		if err != nil {
			return nil, fmt.Errorf("providers policy: %s: verified_at must be YYYY-MM-DD", name)
		}
	}

	return p, nil
}

// Get is the record of a provider, all false when absent.
func (a *Policies) Get(name string) Policy {
	if a == nil {
		return Policy{}
	}

	return a.Providers[name]
}

// Rules are the global switches of the policy.
type Rules struct {
	CommercialMode  bool // providers with unconfirmed terms are skipped
	NoTraining      bool // anything sending audio or data needs no_training
	AllowUnverified bool // adapters not checked against official docs may run
	RawResults      bool // RAW_RESULTS: raw responses may be included at all
}

// Decide is nil when the provider may run for the job, else the status
// and error of the refusal. Nothing in a job can loosen it.
func (a *Policies) Decide(p Provider, job *models.Job, rules Rules) (models.Status, *models.ProviderError) {
	name := p.Name()
	info := Describe(p)
	pol := a.Get(name)

	if !pol.Enabled {
		return models.StatusDisabled, models.NewError(models.CodeProviderDisabled, "disabled in the providers policy", false, nil)
	}

	if !info.Verified && !rules.AllowUnverified {
		return models.StatusUnavailable, models.NewError(models.CodeUnverified, "the adapter is not verified against the official documentation (ALLOW_UNVERIFIED_PROVIDERS=false)", false, nil)
	}

	if rules.CommercialMode {
		switch {
		case !pol.CommercialAllowed:
			return models.StatusSkipped, models.NewError(models.CodePolicyBlocked, "commercial use is not confirmed for "+name, false, nil)
		case pol.VerifiedAt == nil:
			return models.StatusSkipped, models.NewError(models.CodePolicyBlocked, "the terms of "+name+" are not verified (verified_at)", false, nil)
		}
	}

	external := info.SendsAudio || info.SendsData
	if external && rules.NoTraining && !pol.NoTraining {
		return models.StatusSkipped, models.NewError(models.CodePolicyBlocked, name+" is not confirmed to never train on the data (no_training)", false, nil)
	}

	if info.SendsAudio && job != nil && job.Unreleased && !pol.UnreleasedAllowed {
		return models.StatusSkipped, models.NewError(models.CodePolicyBlocked, name+" may not receive unreleased music (unreleased_allowed)", false, nil)
	}

	return "", nil
}

// Raw reports whether raw responses of name may go into the report.
func (a *Policies) Raw(name string, rules Rules, asked bool) bool {
	return asked && rules.RawResults && a.Get(name).RawAllowed
}

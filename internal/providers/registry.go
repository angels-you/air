package providers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/angels-you/air/models"
)

// Names of the providers the core knows by name.
const (
	FFmpeg           = "ffmpeg"
	OpenAISummary    = "openai_summary"
	OpenAIEmbeddings = "openai_embeddings"
)

// Registry knows every provider of this instance, enabled or not.
type Registry struct {
	Profiles *Profiles
	// BundleFull replaces four individual providers in the server's full plan.
	BundleFull bool
	// RawResults is RAW_RESULTS: raw responses may go into a report that asks for them
	RawResults bool

	order []string
	list  map[string]Provider
}

// Register adds a provider; the order of registration is the order of
// the report.
func (a *Registry) Register(p Provider) {
	if a.list == nil {
		a.list = map[string]Provider{}
	}

	name := p.Name()
	if _, ok := a.list[name]; !ok {
		a.order = append(a.order, name)
	}

	a.list[name] = p
}

// Get is a provider by name.
func (a *Registry) Get(name string) (Provider, bool) {
	p, ok := a.list[name]
	return p, ok
}

// Names are every registered provider in order.
func (a *Registry) Names() []string {
	return slices.Clone(a.order)
}

// Enabled are the providers enabled by the configuration.
func (a *Registry) Enabled() []string {
	var out []string
	for _, name := range a.order {
		if a.list[name].Enabled() {
			out = append(out, name)
		}
	}

	return out
}

// Check validates the enabled providers: their configuration and
// credentials. The errors are per provider, never fatal: a provider with
// a missing key is unavailable, the service still starts.
func (a *Registry) Check() map[string]error {
	out := map[string]error{}
	for _, name := range a.order {
		p := a.list[name]
		if !p.Enabled() {
			continue
		}

		c, ok := p.(Checker)
		if !ok {
			continue
		}

		err := c.Check()
		if err != nil {
			out[name] = err
		}
	}

	return out
}

// State is the state of one provider for /ready and the start log.
type State struct {
	Name         string              `json:"name"`
	Kind         models.Kind         `json:"kind"`
	Enabled      bool                `json:"enabled"`
	Available    bool                `json:"available"`
	Verified     bool                `json:"verified"`
	Capabilities []models.Capability `json:"capabilities"`
	Reason       string              `json:"reason,omitempty"`
}

// Health asks every enabled provider; a provider without a health check
// is available when its configuration is valid.
func (a *Registry) Health(ctx context.Context) []State {
	var out []State
	for _, name := range a.order {
		p := a.list[name]
		info := Describe(p)
		s := State{Name: name, Kind: info.Kind, Enabled: p.Enabled(), Verified: info.Verified, Capabilities: p.Capabilities()}

		if !s.Enabled {
			out = append(out, s)
			continue
		}

		s.Available = true
		if c, ok := p.(Checker); ok {
			if err := c.Check(); err != nil {
				s.Available, s.Reason = false, err.Error()
			}
		}

		if h, ok := p.(HealthChecker); ok && s.Available {
			hctx, cancel := context.WithTimeout(ctx, 3*time.Second)
			err := h.Health(hctx)
			cancel()

			if err != nil {
				s.Available, s.Reason = false, err.Error()
			}
		}

		out = append(out, s)
	}

	return out
}

// Planned is one provider to run for a job.
type Planned struct {
	Provider Provider
	Info     Info
	Raw      bool // raw responses allowed in the report
}

// Plan is the providers of a job: those that run and the refusals.
type Plan struct {
	Profile      string
	WaveformOnly bool // no audio file or FFmpeg
	Summary      bool // a music report was asked for (even if the summary cannot run: the report is then partial), else a technical analysis
	Run          []*Planned
	Refused      []*models.ProviderResult
	Warnings     []string
}

// Names of the planned providers.
func (a *Plan) Names() []string {
	out := make([]string, 0, len(a.Run))
	for _, p := range a.Run {
		out = append(out, p.Provider.Name())
	}

	return out
}

// Has reports a planned provider.
func (a *Plan) Has(name string) bool {
	for _, p := range a.Run {
		if p.Provider.Name() == name {
			return true
		}
	}

	return false
}

// ErrProfile is an unknown profile or a custom profile without providers.
var ErrProfile = errors.New("providers: invalid profile")

// Plan decides which providers run for job: the profile (or the job
// list), the mandatory stages, the exclusions, the configuration and the
// capabilities the options ask for.
func (a *Registry) Plan(job *models.Job, defaultProfile string) (*Plan, error) {
	o := job.Options
	name := o.Profile
	if name == "" {
		name = defaultProfile
	}

	prof, ok := a.Profiles.Get(name)
	if !ok {
		return nil, fmt.Errorf("%w: unknown profile %q", ErrProfile, name)
	}

	plan := &Plan{Profile: name}

	// the candidates: the job list, else the profile
	var names []string
	switch {
	case len(o.Providers) > 0:
		names = dedupe(o.Providers)
	case prof.FromJob:
		return nil, fmt.Errorf("%w: profile %s needs options.providers", ErrProfile, name)
	case prof.All:
		names = remove(a.Names(), models.RunpodBundle)
	default:
		names = a.Profiles.Expand(name)
	}

	// Only the server can combine models in full. Explicit provider lists stay independent.
	if name == models.RunpodBundle {
		if len(o.Providers) != 0 || len(o.Exclude) != 0 {
			return nil, fmt.Errorf("%w: runpod_bundle has a fixed provider list", ErrProfile)
		}
	} else if slices.Contains(names, models.RunpodBundle) {
		return nil, fmt.Errorf("%w: runpod_bundle requires its own profile", ErrProfile)
	} else if name == "full" && prof.All && a.BundleFull && len(o.Providers) == 0 {
		names = a.combineModels(names, o.Exclude)
	}

	plan.WaveformOnly = job.WaveformOnly()
	summary := !plan.WaveformOnly && o.Summary && prof.WantsSummary()

	// Keep math available even if the preferred analyzers are unavailable.
	if !plan.WaveformOnly {
		names = prepend(names, FFmpeg)
	}
	if _, registered := a.Get(models.StructureGPT); registered && slices.Contains(names, models.SongFormer) {
		names = appendOnce(names, models.StructureGPT)
	}
	if _, registered := a.Get(models.StructureMath); registered {
		names = appendOnce(names, models.StructureMath)
	}
	if summary {
		names = appendOnce(names, OpenAISummary)
	} else {
		names = remove(names, OpenAISummary)
	}

	// the embeddings of the summary need the summary
	if !summary && slices.Contains(names, OpenAIEmbeddings) {
		names = remove(names, OpenAIEmbeddings)
		plan.Warnings = append(plan.Warnings, "openai_embeddings needs the summary: not run")
	}

	for _, x := range o.Exclude {
		if x == FFmpeg || x == models.StructureMath {
			plan.Warnings = append(plan.Warnings, x+" is mandatory and cannot be excluded")
			continue
		}

		names = remove(names, x)
	}

	// registration order, unknown names at the end
	sort.SliceStable(names, func(i, j int) bool { return a.index(names[i]) < a.index(names[j]) })

	for _, n := range names {
		p, ok := a.list[n]
		if !ok {
			r := &models.ProviderResult{Provider: n, Status: models.StatusUnavailable, Error: models.NewError(models.CodeNotImplemented, "unknown provider", false, nil)}
			plan.Refused = append(plan.Refused, r)
			continue
		}

		refusal := a.admit(p, job)
		if refusal != nil {
			plan.Refused = append(plan.Refused, refusal)
			continue
		}

		plan.Run = append(plan.Run, &Planned{
			Provider: p,
			Info:     Describe(p),
			Raw:      o.Raw && a.RawResults,
		})
	}

	for _, p := range plan.Run {
		c := p.Info.AfterCapability
		if c == "" {
			continue
		}
		p.Info.After = slices.Clone(p.Info.After)
		for _, source := range plan.Run {
			if source != p && source.Info.Stage == p.Info.Stage && slices.Contains(source.Provider.Capabilities(), c) {
				p.Info.After = appendOnce(p.Info.After, source.Provider.Name())
			}
		}
	}

	// asked for, not admitted: a refused summary makes a partial music
	// report, never a complete technical analysis
	plan.Summary = slices.Contains(names, OpenAISummary)
	return plan, nil
}

// combineModels preserves individual routing if any bundled model is excluded.
func (a *Registry) combineModels(names, exclude []string) []string {
	components := []string{"clap", "demucs", "allinone", "whisper"}
	for _, name := range exclude {
		if name == models.RunpodBundle || slices.Contains(components, name) {
			return names
		}
	}
	for _, name := range components {
		names = remove(names, name)
	}
	return append(names, models.RunpodBundle)
}

// admit is nil when p may run for job, else its refusal.
func (a *Registry) admit(p Provider, job *models.Job) *models.ProviderResult {
	if !p.Enabled() {
		return Skip(p, models.StatusDisabled, models.CodeProviderDisabled, "not enabled in the configuration")
	}

	if c, ok := p.(Checker); ok {
		if err := c.Check(); err != nil {
			e := models.AsError(err)
			code := e.Code
			if code == models.CodeInternal {
				code = models.CodeMissingCredentials
			}
			return Skip(p, models.StatusUnavailable, code, e.Message)
		}
	}

	if c := Describe(p).AfterCapability; c != "" && !job.Options.Wants(c) {
		return Skip(p, models.StatusSkipped, models.CodeNotRequested, "input capability disabled by the options")
	}

	// Structure controls publication and optional models. The built-in
	// waveform analyzer runs even when sections are hidden.
	wanted := p.Name() == models.StructureMath
	for _, c := range p.Capabilities() {
		if job.Options.Wants(c) {
			wanted = true
			break
		}
	}

	if !wanted {
		return Skip(p, models.StatusSkipped, models.CodeNotRequested, "none of its capabilities is requested by the options")
	}

	return nil
}

// index is the registration position, unknown last.
func (a *Registry) index(name string) int {
	i := slices.Index(a.order, name)
	if i < 0 {
		return len(a.order)
	}

	return i
}

// Profile is one analysis profile of config/profiles.json.
type Profile struct {
	Description string   `json:"description"`
	Extends     string   `json:"extends"`
	Providers   []string `json:"providers"`
	Summary     *bool    `json:"summary"`  // false: technical analysis
	All         bool     `json:"all"`      // every enabled and allowed provider
	FromJob     bool     `json:"from_job"` // the providers come from the job
}

// WantsSummary reports a music report profile.
func (a Profile) WantsSummary() bool {
	return a.Summary == nil || *a.Summary
}

// Profiles are config/profiles.json.
type Profiles struct {
	Default  string             `json:"default"`
	Profiles map[string]Profile `json:"profiles"`
}

// LoadProfiles reads and checks the profiles file.
func LoadProfiles(path string) (*Profiles, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("profiles: %w", err)
	}

	p := &Profiles{}
	err = json.Unmarshal(data, p)
	if err != nil {
		return nil, fmt.Errorf("profiles: %s: %w", path, err)
	}

	return p, p.Validate()
}

// Validate checks the extends chains.
func (a *Profiles) Validate() error {
	if len(a.Profiles) == 0 {
		return errors.New("profiles: no profile")
	}

	for name := range a.Profiles {
		seen := map[string]bool{}
		for n := name; n != ""; n = a.Profiles[n].Extends {
			if seen[n] {
				return fmt.Errorf("profiles: %s extends itself", name)
			}
			seen[n] = true

			if _, ok := a.Profiles[n]; !ok {
				return fmt.Errorf("profiles: %s extends unknown %s", name, n)
			}
		}
	}

	return nil
}

// Get is a profile by name.
func (a *Profiles) Get(name string) (Profile, bool) {
	if a == nil {
		return Profile{}, false
	}

	p, ok := a.Profiles[name]
	return p, ok
}

// Expand is the provider list of a profile with every profile it
// extends, parents first.
func (a *Profiles) Expand(name string) []string {
	var chain []string
	for n := name; n != ""; n = a.Profiles[n].Extends {
		chain = append([]string{n}, chain...)
	}

	var out []string
	for _, n := range chain {
		for _, p := range a.Profiles[n].Providers {
			out = appendOnce(out, p)
		}
	}

	return out
}

// dedupe keeps the first of every name, trimmed and lower case.
func dedupe(list []string) []string {
	var out []string
	for _, s := range list {
		s = strings.ToLower(strings.TrimSpace(s))
		if s != "" {
			out = appendOnce(out, s)
		}
	}

	return out
}

// appendOnce appends s when missing.
func appendOnce(list []string, s string) []string {
	if slices.Contains(list, s) {
		return list
	}

	return append(list, s)
}

// prepend puts s first when missing.
func prepend(list []string, s string) []string {
	if slices.Contains(list, s) {
		return list
	}

	return append([]string{s}, list...)
}

// remove drops s.
func remove(list []string, s string) []string {
	return slices.DeleteFunc(slices.Clone(list), func(x string) bool { return x == s })
}

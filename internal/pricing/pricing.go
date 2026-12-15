// Package pricing turns provider usage into an estimated cost from
// config/pricing.json and keeps the budget of a job. Prices are set by an
// administrator from the official price pages: AIR ships no invented
// price. A cost is always an estimate (estimated: true), never billing.
package pricing

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"

	"github.com/angels-you/air/models"
)

// Table is config/pricing.json.
type Table struct {
	Version  string  `json:"version"`
	Currency string  `json:"currency"`
	Prices   []Price `json:"prices"`
}

// Price of one provider and model ("*": any model). Every component is
// optional; a call that uses a component without a price has an unknown
// cost.
type Price struct {
	Provider string `json:"provider"`
	Model    string `json:"model"`

	InputPer1M      *float64 `json:"input_per_1m_tokens"`
	CachedPer1M     *float64 `json:"cached_input_per_1m_tokens"`
	AudioInputPer1M *float64 `json:"audio_input_per_1m_tokens"`
	OutputPer1M     *float64 `json:"output_per_1m_tokens"`
	PerSecond       *float64 `json:"per_second"`
	PerMinute       *float64 `json:"per_minute"`
	PerRequest      *float64 `json:"per_request"`
	PerTrack        *float64 `json:"per_track"`
	PerBatch        *float64 `json:"per_batch"`
	BatchSize       int      `json:"batch_size"`

	// AudioTokensPerSecond converts audio time into audio tokens for an
	// estimate before the call (the real count comes with the usage)
	AudioTokensPerSecond *float64 `json:"audio_tokens_per_second"`
	Source               string   `json:"source"`      // the official price page
	VerifiedAt           *string  `json:"verified_at"` // date the administrator checked it
	Notes                string   `json:"notes,omitempty"`
}

// Load reads a pricing file; a missing file is an empty table.
func Load(path string) (*Table, error) {
	t := &Table{Currency: "USD"}
	if path == "" {
		return t, nil
	}

	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return t, nil
	}
	if err != nil {
		return nil, fmt.Errorf("pricing: %w", err)
	}

	err = json.Unmarshal(data, t)
	if err != nil {
		return nil, fmt.Errorf("pricing: %s: %w", path, err)
	}

	if t.Currency == "" {
		t.Currency = "USD"
	}

	for i, p := range t.Prices {
		if p.Provider == "" {
			return nil, fmt.Errorf("pricing: entry %d has no provider", i)
		}

		for _, v := range []*float64{p.InputPer1M, p.CachedPer1M, p.AudioInputPer1M, p.OutputPer1M, p.PerSecond, p.PerMinute, p.PerRequest, p.PerTrack, p.PerBatch} {
			if v != nil && (*v < 0 || math.IsNaN(*v) || math.IsInf(*v, 0)) {
				return nil, fmt.Errorf("pricing: entry %d (%s) has an invalid price", i, p.Provider)
			}
		}
	}

	return t, nil
}

// Find is the price of provider and model: the exact model first, then
// a prefix entry ("gpt-x*"), then "*".
func (a *Table) Find(provider, model string) (*Price, string) {
	if a == nil {
		return nil, ""
	}

	var prefix, any *Price
	for i := range a.Prices {
		p := &a.Prices[i]
		if p.Provider != provider {
			continue
		}

		switch {
		case p.Model == model && model != "":
			return p, provider + "/" + p.Model
		case strings.HasSuffix(p.Model, "*") && p.Model != "*" && strings.HasPrefix(model, strings.TrimSuffix(p.Model, "*")):
			if prefix == nil {
				prefix = p
			}
		case p.Model == "*" || p.Model == "":
			if any == nil {
				any = p
			}
		}
	}

	switch {
	case prefix != nil:
		return prefix, provider + "/" + prefix.Model
	case any != nil:
		return any, provider + "/*"
	}

	// Both text providers use the same Responses model and token rates.
	if provider == "openai_lyrics" {
		return a.Find("openai_summary", model)
	}
	return nil, ""
}

// ErrUnknown is a usage that cannot be priced.
var ErrUnknown = errors.New("pricing: unknown price")

// Cost of usage for provider and model, in the table currency.
func (a *Table) Cost(provider, model string, u *models.Usage) (float64, string, error) {
	p, id := a.Find(provider, model)
	if p == nil {
		return 0, "", fmt.Errorf("%w: no entry for %s %s", ErrUnknown, provider, model)
	}

	if u == nil {
		u = &models.Usage{}
	}

	total := 0.0
	need := func(price *float64, qty float64, scale float64, what string) error {
		if qty <= 0 {
			return nil
		}

		if price == nil {
			return fmt.Errorf("%w: %s of %s %s", ErrUnknown, what, provider, model)
		}

		total += *price * qty / scale
		return nil
	}

	text := float64(u.InputTokens - u.AudioInputTokens - u.CachedTokens)
	cached := float64(u.CachedTokens)
	if p.CachedPer1M == nil {
		text += cached
		cached = 0
	}

	audioPrice := p.AudioInputPer1M
	audio := float64(u.AudioInputTokens)
	if audio == 0 && u.AudioSeconds > 0 && audioPrice != nil && p.AudioTokensPerSecond != nil {
		audio = u.AudioSeconds * *p.AudioTokensPerSecond
	}

	var errs []error
	errs = append(errs, need(p.InputPer1M, text, 1e6, "input tokens"))
	errs = append(errs, need(p.CachedPer1M, cached, 1e6, "cached tokens"))
	errs = append(errs, need(audioPrice, audio, 1e6, "audio tokens"))
	errs = append(errs, need(p.OutputPer1M, float64(u.OutputTokens), 1e6, "output tokens"))

	// audio time: per second, else per minute
	switch {
	case u.AudioSeconds > 0 && p.PerSecond != nil:
		total += *p.PerSecond * u.AudioSeconds
	case u.AudioSeconds > 0 && p.PerMinute != nil:
		total += *p.PerMinute * u.AudioSeconds / 60
	}

	if p.PerRequest != nil {
		total += *p.PerRequest * float64(max(u.Requests, 1))
	}

	if p.PerTrack != nil {
		total += *p.PerTrack
	}

	if p.PerBatch != nil && p.BatchSize > 0 {
		total += *p.PerBatch / float64(p.BatchSize)
	}

	err := errors.Join(errs...)
	if err != nil {
		return 0, id, err
	}

	// a price entry that prices nothing this call uses is not a price
	if !p.prices(u) {
		return 0, id, fmt.Errorf("%w: the entry of %s %s prices none of the usage", ErrUnknown, provider, model)
	}

	return round6(total), id, nil
}

// prices reports whether the entry has a price for some part of u.
func (a *Price) prices(u *models.Usage) bool {
	switch {
	case a.PerRequest != nil, a.PerTrack != nil, a.PerBatch != nil:
		return true
	case u.AudioSeconds > 0 && (a.PerSecond != nil || a.PerMinute != nil):
		return true
	case u.AudioSeconds > 0 && a.AudioInputPer1M != nil && a.AudioTokensPerSecond != nil:
		return true
	case u.InputTokens > 0 && a.InputPer1M != nil:
		return true
	case u.OutputTokens > 0 && a.OutputPer1M != nil:
		return true
	}

	return false
}

// round6 rounds to a millionth of the currency.
func round6(v float64) float64 {
	return math.Round(v*1e6) / 1e6
}

// Budget is the spending limit of one job: providers reserve their
// estimate before they run (atomically, in parallel) and settle with the
// cost of their real usage. Limit 0 is no limit.
type Budget struct {
	Limit float64

	mu       sync.Mutex
	reserved map[string]float64
	spent    float64
	exceeded int
}

// Reserve takes amount for name; false when it does not fit.
func (a *Budget) Reserve(name string, amount float64) bool {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.reserved == nil {
		a.reserved = map[string]float64{}
	}

	if a.Limit > 0 && a.spent+a.sum()+amount > a.Limit+1e-9 {
		a.exceeded++
		return false
	}

	a.reserved[name] += amount
	return true
}

// Settle replaces the reservation of name with its real cost: a call
// costs what it costs even beyond its reservation (it already ran).
func (a *Budget) Settle(name string, cost float64) {
	a.mu.Lock()
	defer a.mu.Unlock()

	delete(a.reserved, name)
	a.spent += cost
}

// Release drops the reservation of name without a cost.
func (a *Budget) Release(name string) {
	a.mu.Lock()
	defer a.mu.Unlock()

	delete(a.reserved, name)
}

// Spent is the settled total.
func (a *Budget) Spent() float64 {
	a.mu.Lock()
	defer a.mu.Unlock()

	return round6(a.spent)
}

// Available is what is left; +Inf without a limit.
func (a *Budget) Available() float64 {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.Limit <= 0 {
		return math.Inf(1)
	}

	return a.Limit - a.spent - a.sum()
}

// Exceeded is the number of refused reservations.
func (a *Budget) Exceeded() int {
	a.mu.Lock()
	defer a.mu.Unlock()

	return a.exceeded
}

// sum of the reservations; under the lock.
func (a *Budget) sum() float64 {
	s := 0.0
	for _, v := range a.reserved {
		s += v
	}

	return s
}

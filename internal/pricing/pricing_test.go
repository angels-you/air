package pricing

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"

	"github.com/angels-you/air/models"
)

func p(v float64) *float64 { return &v }

func near(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func table() *Table {
	return &Table{Currency: "USD", Prices: []Price{
		{Provider: "openai_summary", Model: "gpt-x-mini", InputPer1M: p(0.5), OutputPer1M: p(2)},
		{Provider: "openai_summary", Model: "gpt-*", InputPer1M: p(1), CachedPer1M: p(0.1), OutputPer1M: p(4)},
		{Provider: "openai_summary", Model: "*", InputPer1M: p(10), OutputPer1M: p(40)},
		{Provider: "openai_audio", Model: "*", InputPer1M: p(1), AudioInputPer1M: p(10), OutputPer1M: p(4), AudioTokensPerSecond: p(10)},
		{Provider: "transcribe", Model: "*", PerMinute: p(0.006)},
		{Provider: "persecond", Model: "*", PerSecond: p(0.001)},
		{Provider: "perrequest", Model: "*", PerRequest: p(0.002)},
		{Provider: "pertrack", Model: "*", PerTrack: p(0.05)},
		{Provider: "perbatch", Model: "*", PerBatch: p(1), BatchSize: 100},
		{Provider: "nulls", Model: "*"},
		{Provider: "tokensonly", Model: "*", InputPer1M: p(1)},
	}}
}

func TestFind(t *testing.T) {
	tb := table()

	cases := []struct{ model, id string }{
		{"gpt-x-mini", "openai_summary/gpt-x-mini"},
		{"gpt-y", "openai_summary/gpt-*"},
		{"o9", "openai_summary/*"},
		{"", "openai_summary/*"},
	}
	for _, c := range cases {
		_, id := tb.Find("openai_summary", c.model)
		if id != c.id {
			t.Errorf("Find(%q) = %s, want %s", c.model, id, c.id)
		}
	}

	if pr, _ := tb.Find("missing", "x"); pr != nil {
		t.Error("Find of an unknown provider")
	}
	var nilTable *Table
	if pr, _ := nilTable.Find("x", "y"); pr != nil {
		t.Error("nil table")
	}
}

func TestCostTokens(t *testing.T) {
	tb := table()

	c, id, err := tb.Cost("openai_summary", "gpt-y", &models.Usage{InputTokens: 1_000_000, CachedTokens: 200_000, OutputTokens: 500_000})
	if err != nil {
		t.Fatal(err)
	}
	// 800k text * 1 + 200k cached * 0.1 + 500k out * 4
	if !near(c, 0.8+0.02+2) || id != "openai_summary/gpt-*" {
		t.Errorf("cost = %v %s", c, id)
	}

	// no cached price: cached tokens are billed as input
	c, _, err = tb.Cost("openai_summary", "gpt-x-mini", &models.Usage{InputTokens: 1_000_000, CachedTokens: 500_000})
	if err != nil || !near(c, 0.5) {
		t.Errorf("cached without price = %v %v", c, err)
	}
}

func TestCostAudioTokens(t *testing.T) {
	tb := table()

	c, _, err := tb.Cost("openai_audio", "m", &models.Usage{InputTokens: 300_000, AudioInputTokens: 200_000, OutputTokens: 100_000})
	if err != nil {
		t.Fatal(err)
	}
	if !near(c, 0.1+2+0.4) {
		t.Errorf("audio tokens cost = %v", c)
	}

	// estimate from seconds: 60 s * 10 tokens/s = 600 audio tokens
	c, _, err = tb.Cost("openai_audio", "m", &models.Usage{AudioSeconds: 60})
	if err != nil || !near(c, 600*10/1e6) {
		t.Errorf("audio seconds estimate = %v %v", c, err)
	}
}

func TestCostTimeRequestTrackBatch(t *testing.T) {
	tb := table()

	cases := []struct {
		provider string
		u        *models.Usage
		want     float64
	}{
		{"transcribe", &models.Usage{AudioSeconds: 90}, 0.009},
		{"persecond", &models.Usage{AudioSeconds: 30}, 0.03},
		{"perrequest", &models.Usage{}, 0.002},
		{"perrequest", nil, 0.002},
		{"perrequest", &models.Usage{Requests: 3}, 0.006},
		{"pertrack", &models.Usage{Requests: 5, AudioSeconds: 200}, 0.05},
		{"perbatch", &models.Usage{}, 0.01},
	}

	for _, c := range cases {
		got, _, err := tb.Cost(c.provider, "any", c.u)
		if err != nil {
			t.Errorf("%s: %v", c.provider, err)
			continue
		}
		if !near(got, c.want) {
			t.Errorf("%s: cost %v, want %v", c.provider, got, c.want)
		}
	}
}

func TestCostUnknown(t *testing.T) {
	tb := table()

	cases := []struct {
		provider string
		u        *models.Usage
	}{
		{"missing", &models.Usage{InputTokens: 10}},
		{"nulls", &models.Usage{InputTokens: 10}},
		{"nulls", &models.Usage{}},
		{"tokensonly", &models.Usage{InputTokens: 10, OutputTokens: 10}}, // output has no price
		{"tokensonly", &models.Usage{AudioSeconds: 10}},                  // prices none of the usage
		{"transcribe", &models.Usage{}},                                  // nothing to price
	}

	for _, c := range cases {
		_, _, err := tb.Cost(c.provider, "x", c.u)
		if !errors.Is(err, ErrUnknown) {
			t.Errorf("%s %+v: want ErrUnknown, got %v", c.provider, c.u, err)
		}
	}
}

// the shipped config/pricing.json has only null prices: every cost is unknown
func TestShippedPricingIsUnknown(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	path := filepath.Join(filepath.Dir(file), "..", "..", "config", "pricing.json")

	tb, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(tb.Prices) == 0 {
		t.Fatal("no entries")
	}

	for _, pr := range tb.Prices {
		_, _, err := tb.Cost(pr.Provider, "any-model", &models.Usage{InputTokens: 1000, OutputTokens: 1000, AudioSeconds: 60, Requests: 1})
		if !errors.Is(err, ErrUnknown) {
			t.Errorf("%s: shipped price is not unknown: %v", pr.Provider, err)
		}
	}
}

func TestLoad(t *testing.T) {
	dir := t.TempDir()

	tb, err := Load(filepath.Join(dir, "missing.json"))
	if err != nil || tb.Currency != "USD" || len(tb.Prices) != 0 {
		t.Errorf("missing file: %+v %v", tb, err)
	}
	if tb, err := Load(""); err != nil || tb == nil {
		t.Errorf("empty path: %v", err)
	}

	write := func(s string) string {
		path := filepath.Join(dir, fmt.Sprintf("p%d.json", len(s)))
		os.WriteFile(path, []byte(s), 0o600)
		return path
	}

	if _, err := Load(write(`{"prices":[{"model":"*"}]}`)); err == nil {
		t.Error("entry without provider accepted")
	}
	if _, err := Load(write(`{"prices":[{"provider":"x","per_request":-1}]}`)); err == nil {
		t.Error("negative price accepted")
	}
	if _, err := Load(write(`{not json`)); err == nil {
		t.Error("invalid json accepted")
	}
	tb, err = Load(write(`{"prices":[{"provider":"x","model":"*","per_request":0.5}]}`))
	if err != nil || tb.Currency != "USD" {
		t.Errorf("valid file: %+v %v", tb, err)
	}
}

func TestBudgetBasics(t *testing.T) {
	b := &Budget{Limit: 1}

	if !b.Reserve("summary", 0.4) {
		t.Fatal("first reservation")
	}
	if b.Reserve("a", 0.7) {
		t.Error("reservation over the limit")
	}
	if b.Exceeded() != 1 {
		t.Errorf("exceeded = %d", b.Exceeded())
	}
	if !b.Reserve("a", 0.6) {
		t.Error("exact fit refused")
	}
	if !near(b.Available(), 0) {
		t.Errorf("available = %v", b.Available())
	}

	b.Settle("a", 0.1)
	if !near(b.Spent(), 0.1) || !near(b.Available(), 0.5) {
		t.Errorf("after settle: spent %v available %v", b.Spent(), b.Available())
	}

	b.Release("summary")
	if !near(b.Available(), 0.9) {
		t.Errorf("after release: %v", b.Available())
	}

	// a call costs what it costs, even beyond its reservation
	b.Reserve("c", 0.1)
	b.Settle("c", 2)
	if !near(b.Spent(), 2.1) || b.Available() >= 0 {
		t.Errorf("overspend: spent %v available %v", b.Spent(), b.Available())
	}

	free := &Budget{}
	if !free.Reserve("x", 1e9) || !math.IsInf(free.Available(), 1) {
		t.Error("limit 0 is no limit")
	}
}

func TestBudgetConcurrent(t *testing.T) {
	b := &Budget{Limit: 1}

	var wg sync.WaitGroup
	var mu sync.Mutex
	granted := 0

	for i := 0; i < 200; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			name := fmt.Sprint("p", i)
			if b.Reserve(name, 0.03) {
				mu.Lock()
				granted++
				mu.Unlock()

				if i%2 == 0 {
					b.Settle(name, 0.03)
				} else {
					b.Release(name)
				}
			}
			_ = b.Available()
		}(i)
	}
	wg.Wait()

	if b.Spent() > 1+1e-9 {
		t.Errorf("spent %v over the limit", b.Spent())
	}
	if granted+b.Exceeded() != 200 {
		t.Errorf("granted %d + exceeded %d != 200", granted, b.Exceeded())
	}
}

// reservations held at once never exceed the limit
func TestBudgetConcurrentHeld(t *testing.T) {
	b := &Budget{Limit: 1}

	var wg sync.WaitGroup
	var mu sync.Mutex
	held := 0.0

	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if b.Reserve(fmt.Sprint("p", i), 0.07) {
				mu.Lock()
				held += 0.07
				mu.Unlock()
			}
		}(i)
	}
	wg.Wait()

	if held > 1+1e-9 {
		t.Errorf("held %v over the limit", held)
	}
	if n := int(math.Round(held / 0.07)); n != 14 {
		t.Errorf("granted %d reservations, want 14", n)
	}
}

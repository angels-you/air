package jobs

import (
	"fmt"
	"log/slog"
	"runtime/debug"
	"slices"
	"sort"
	"sync"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
)

// A report is published in parts (models.Part), each as soon as the
// providers it is made of have ended, in any status. A part is a cut of
// the report: the same aggregation makes both, so a part published early
// equals the block of the final report as long as every provider that can
// feed the block declares the capability below.

// partRule tells which planned providers a message waits for.
type partRule struct {
	caps  []models.Capability // every planned provider with one of them
	names []string            // and these providers
	not   []string            // but never these
	asked func(o models.Options, plan *providers.Plan) bool
}

// always: the part does not depend on an option.
func always(models.Options, *providers.Plan) bool { return true }

// summarized: a music report was asked for.
func summarized(_ models.Options, plan *providers.Plan) bool { return plan.Summary }

// partRules by message key.
var partRules = map[string]partRule{
	string(models.PartBase): {names: []string{providers.FFmpeg}, asked: always},

	// ffmpeg reads the embedded tags too, but they are in technical
	string(models.PartFingerprint): {
		caps:  []models.Capability{models.CapabilityFingerprint, models.CapabilityRecognition, models.CapabilityMetadata},
		not:   []string{providers.FFmpeg},
		asked: always,
	},

	// Standalone structure analyzers only contribute a grid. The combined
	// provider can also supply the tempo, so wait for its result.
	string(models.PartTone): {
		caps:  []models.Capability{models.CapabilityTempo, models.CapabilityHarmony},
		not:   []string{"songformer", "allinone"},
		asked: always,
	},

	// the sections and the beat grid of the same analyzer
	string(models.PartStruct): {
		caps:  []models.Capability{models.CapabilityStructure},
		asked: func(o models.Options, _ *providers.Plan) bool { return o.Structure },
	},

	// the words and the stems of the voice; the analysis of the words by
	// the summary is in the sum part
	string(models.PartLyrics): {
		caps:  []models.Capability{models.CapabilityLyrics, models.CapabilitySeparation},
		asked: func(o models.Options, _ *providers.Plan) bool { return o.Lyrics },
	},

	string(models.PartGenres): {names: []string{providers.OpenAISummary}, asked: summarized},
	string(models.PartMood):   {names: []string{providers.OpenAISummary}, asked: summarized},
	string(models.PartSum):    {names: []string{providers.OpenAISummary}, asked: summarized},

	// the summary suggests artists and tracks too
	string(models.PartSimilar): {
		caps:  []models.Capability{models.CapabilitySimilarArtists, models.CapabilitySimilarTracks},
		asked: func(o models.Options, _ *providers.Plan) bool { return o.SimilarArtists || o.SimilarTracks },
	},

	// the audio only: text embeddings are not published
	string(models.PartVectors): {
		caps:  []models.Capability{models.CapabilityAudioEmbedding},
		asked: func(o models.Options, _ *providers.Plan) bool { return o.AudioEmbeddings },
	},
}

// planned are the providers of the plan a rule waits for, by name.
func (a partRule) planned(plan *providers.Plan) []string {
	var out []string

	for _, p := range plan.Run {
		name := p.Provider.Name()
		if slices.Contains(a.not, name) {
			continue
		}

		match := slices.Contains(a.names, name)
		for _, c := range p.Provider.Capabilities() {
			match = match || slices.Contains(a.caps, c)
		}

		if match {
			out = append(out, name)
		}
	}

	sort.Strings(out)
	return out
}

// partStates are the states of every message of the job for the results
// so far, and which of them are final: every provider of the part ended.
//
//	skipped   not asked for, or no provider of the part ran (off,
//	          unavailable, over the budget)
//	complete  every provider of the part that ran answered in full
//	partial   some failed, timed out or answered in part
//	failed    none answered and one failed or timed out; the summary parts
//	          also whenever a summary was asked for and there is none
//
// A provider that did not run is not a failure, as in the job status.
func partStates(o models.Options, plan *providers.Plan, results *providers.Results) (states map[string]*models.PartState, final map[string]bool) {
	states, final = map[string]*models.PartState{}, map[string]bool{}

	for _, key := range models.PartKeys {
		rule := partRules[key]
		names := rule.planned(plan)

		st := &models.PartState{Status: models.StatusSkipped, Providers: names}
		states[key] = st

		if !rule.asked(o, plan) {
			st.Providers = nil
			final[key] = true
			continue
		}

		if len(names) == 0 {
			final[key] = true

			// a refused summary is why the summary parts are missing
			for _, name := range rule.names {
				if name == providers.OpenAISummary && plan.Summary {
					st.Status = models.StatusFailed
					if results.Get(name) != nil {
						st.Providers = []string{name}
					}
				}
			}

			continue
		}

		ended, useful, whole, broken := 0, 0, 0, 0
		for _, name := range names {
			r := results.Get(name)
			if r == nil {
				continue
			}

			ended++
			switch r.Status {
			case models.StatusComplete:
				useful++
				whole++
			case models.StatusPartial:
				useful++
			case models.StatusFailed, models.StatusTimeout:
				broken++
			}
		}

		final[key] = ended == len(names)

		switch {
		case useful == 0 && (broken > 0 || slices.Contains(rule.names, providers.OpenAISummary)):
			st.Status = models.StatusFailed
		case useful == 0:
			st.Status = models.StatusSkipped
		case whole == useful && broken == 0:
			st.Status = models.StatusComplete
		default:
			st.Status = models.StatusPartial
		}
	}

	return states, final
}

// feed publishes the parts of a running job: after every provider result
// it sends the messages that became final. It works in its own goroutine,
// so a slow publish never holds a provider.
type feed struct {
	final func() map[string]bool // the final messages for the results so far
	build func() *models.Result  // the report of the results so far
	send  func(*models.Message)  // publishes; a failure is retried with the final report
	log   *slog.Logger

	wake chan struct{}
	quit chan struct{}
	done sync.WaitGroup
	sent map[string]bool // only the goroutine of the feed
}

// newFeed starts a feed; stop ends it.
func newFeed(final func() map[string]bool, build func() *models.Result, send func(*models.Message), log *slog.Logger) *feed {
	a := &feed{
		final: final, build: build, send: send, log: log,
		wake: make(chan struct{}, 1), quit: make(chan struct{}), sent: map[string]bool{},
	}

	a.done.Add(1)
	go a.loop()

	return a
}

// signal tells that a provider ended; it never blocks.
func (a *feed) signal() {
	select {
	case a.wake <- struct{}{}:
	default:
	}
}

// stop sends what is final and ends the feed; the rest of the parts goes
// with the final report.
func (a *feed) stop() {
	if a == nil {
		return
	}

	close(a.quit)
	a.done.Wait()
}

// loop publishes after every signal and once more at the end.
func (a *feed) loop() {
	defer a.done.Done()

	for {
		select {
		case <-a.wake:
			a.publish()
		case <-a.quit:
			a.publish()
			return
		}
	}
}

// publish sends every final message not sent yet.
func (a *feed) publish() {
	defer func() {
		// a part is never worth the job: the final report publishes it again
		if p := recover(); p != nil {
			a.log.Error("job: parts: panic", "panic", fmt.Sprint(p), "stack", string(debug.Stack()))
		}
	}()

	var keys []string
	final := a.final()
	for _, key := range models.PartKeys {
		if final[key] && !a.sent[key] {
			keys = append(keys, key)
		}
	}

	if len(keys) == 0 {
		return
	}

	// marked first: a part that cannot be built is not tried again here
	for _, key := range keys {
		a.sent[key] = true
	}

	snap := a.build()
	for _, key := range keys {
		m := snap.Message(key)
		if m != nil {
			a.send(m)
		}
	}
}

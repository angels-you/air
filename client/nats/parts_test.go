package airnats_test

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/angels-you/air/client"
	"github.com/angels-you/air/client/nats"
	"github.com/angels-you/air/internal/config"
	"github.com/angels-you/air/models"
)

// report is a scripted report with every block.
func report(j *models.Job) *models.Result {
	bpm, yes, four := 120.0, true, "4/4"
	state := func(providers ...string) *models.PartState {
		return &models.PartState{Status: models.StatusComplete, Providers: providers}
	}

	return &models.Result{
		SchemaVersion: models.SchemaVersion, JobID: j.JobID, ID: j.ID, UID: j.UID,
		Status: models.StatusPartial, Profile: "standard", Started: 10, Finished: 20, ElapsedMS: 10000,
		Technical: &models.Technical{Format: "flac"},
		Music: &models.Music{
			BPM: &bpm, TimeSignature: &four, Beats: []float64{0.5, 1}, Downbeats: []float64{0.5},
			Stems: map[string]any{"vocal_presence": 0.8},
		},
		Structure:    []models.Section{{Start: 0, End: 10, Label: "intro"}},
		Fingerprints: []models.Fingerprint{{Provider: "chromaprint", Fingerprint: "AQAA"}},
		Recognition: []*models.Recognition{
			{Matched: true, Provider: "audd", Method: models.MethodAudioFingerprint, Title: "T"},
			{Matched: true, Provider: "openai_lyrics", Method: models.MethodLyricsInference, Title: "T"},
		},
		Lyrics: &models.Lyrics{
			Available: true, Language: "en", Text: "la la", Provider: "whisper",
			Summary: "about singing", Topics: []string{"joy"}, Explicit: &yes,
		},
		Summary: &models.Summary{
			Genres:      models.SummaryGenres{Primary: "pop"},
			Moods:       []string{"dreamy"},
			Activities:  []string{"night_drive"},
			Description: models.Descriptions{Short: "a pop song"},
			SearchText:  "dreamy pop",
		},
		SimilarArtists: []models.SimilarArtist{{Name: "Beach House", Provider: "openai_summary"}},
		Embeddings: []models.Embedding{
			{Type: models.EmbeddingAudio, Provider: "clap", Vector: []float32{1, 0}},
			{Type: models.EmbeddingDescription, Provider: "openai_embeddings", Vector: []float32{0, 1}},
		},
		Provenance: map[string]models.Provenance{
			"music.bpm":      {Provider: "librosa", Method: "beat_tracking"},
			"lyrics.text":    {Provider: "whisper"},
			"lyrics.summary": {Provider: "openai_summary"},
		},
		Providers: map[string]*models.ProviderState{
			"ffmpeg":  {Status: models.StatusComplete},
			"librosa": {Status: models.StatusComplete, ElapsedMS: 700},
		},
		Parts: map[string]*models.PartState{
			"base": state("ffmpeg"), "fingerprint": state("chromaprint"), "tone": state("librosa"),
			"struct": {Status: models.StatusSkipped}, "lyrics": state("whisper"),
			"genres": state("openai_summary"), "mood": state("openai_summary"), "sum": state("openai_summary"),
			"similar": state("openai_summary"), "vectors": state("clap"),
		},
		Cost:     models.CostReport{Currency: "USD", Total: 0.01},
		Warnings: []string{"one"},
		Meta:     j.Meta,
	}
}

// inbox collects the parts of every subscription by subject.
type inbox struct {
	mu   sync.Mutex
	got  map[string][]any
	seen chan struct{}
}

func (a *inbox) put(part string, v any) {
	a.mu.Lock()
	a.got[part] = append(a.got[part], v)
	a.mu.Unlock()

	select {
	case a.seen <- struct{}{}:
	default:
	}
}

// count of every received message.
func (a *inbox) count() int {
	a.mu.Lock()
	defer a.mu.Unlock()

	n := 0
	for _, list := range a.got {
		n += len(list)
	}
	return n
}

// wait until n messages arrived and nothing more follows.
func (a *inbox) wait(t *testing.T, n int) map[string][]any {
	t.Helper()

	deadline := time.After(15 * time.Second)
	for a.count() < n {
		select {
		case <-a.seen:
		case <-time.After(50 * time.Millisecond):
		case <-deadline:
			t.Fatalf("parts: %d of %d: %v", a.count(), n, a.names())
		}
	}

	// a duplicate would come now
	time.Sleep(300 * time.Millisecond)
	if a.count() != n {
		t.Fatalf("parts: %d, want %d: %v", a.count(), n, a.names())
	}

	a.mu.Lock()
	defer a.mu.Unlock()
	return a.got
}

func (a *inbox) names() map[string]int {
	a.mu.Lock()
	defer a.mu.Unlock()

	out := map[string]int{}
	for k, list := range a.got {
		out[k] = len(list)
	}
	return out
}

// subscribeAll opens every subscription of the client.
func subscribeAll(t *testing.T, c *airnats.Client) *inbox {
	t.Helper()

	in := &inbox{got: map[string][]any{}, seen: make(chan struct{}, 1)}
	add := func(stop func(), err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(stop)
	}

	add(c.SubscribeBase(func(v models.ResultBase) { in.put("base", v) }))
	add(c.SubscribeFingerprint(func(v models.ResultFingerprint) { in.put("fingerprint", v) }))
	add(c.SubscribeTone(func(v models.ResultTone) { in.put("tone", v) }))
	add(c.SubscribeStruct(func(v models.ResultStruct) { in.put("struct", v) }))
	add(c.SubscribeLyrics(func(v models.ResultLyrics) { in.put("lyrics", v) }))
	add(c.SubscribeGenres(func(v models.ResultGenres) { in.put("genres", v) }))
	add(c.SubscribeMood(func(v models.ResultMood) { in.put("mood", v) }))
	add(c.SubscribeSum(func(v models.ResultSum) { in.put("sum", v) }))
	add(c.SubscribeSimilar(func(v models.ResultSimilar) { in.put("similar", v) }))
	add(c.SubscribeVectors(func(v models.ResultVectors) { in.put("vectors", v) }))
	add(c.SubscribeComplete(func(v models.ResultComplete) { in.put("complete", v) }))

	return in
}

func TestSubscribeParts(t *testing.T) {
	// base and tone go out while the job runs, the rest with the report
	s := &service{fn: report, early: []string{"base", "tone"}}
	c := start(t, s, nil)
	in := subscribeAll(t, c)

	job := client.NewJob("track-9", "https://storage.example.com/a.flac")
	job.UID = 7
	job.Meta = []byte(`{"k":"v"}`)
	if err := c.Send(context.Background(), job); err != nil {
		t.Fatal(err)
	}

	// ten parts and the end: each once
	got := in.wait(t, 11)
	for part, list := range got {
		if len(list) != 1 {
			t.Fatalf("%s came %d times", part, len(list))
		}
	}

	// every part has the track id and the job
	for part, list := range got {
		for _, v := range list {
			data, _ := json.Marshal(v)
			var h models.PartHead
			if err := json.Unmarshal(data, &h); err != nil {
				t.Fatal(err)
			}
			if h.ID != "track-9" || h.JobID != job.JobID || h.UID != 7 || h.SchemaVersion != models.SchemaVersion || h.Updated == 0 {
				t.Fatalf("%s head = %+v", part, h)
			}
			if string(h.Part) != part {
				t.Fatalf("%s is marked %s", part, h.Part)
			}
		}
	}

	base := got["base"][0].(models.ResultBase)
	if base.Technical == nil || base.Technical.Format != "flac" || base.Status != models.StatusComplete || base.Providers["ffmpeg"] == nil {
		t.Fatalf("base = %+v", base)
	}

	tone := got["tone"][0].(models.ResultTone)
	if tone.Music == nil || *tone.Music.BPM != 120 || tone.Music.Beats != nil || tone.Music.TimeSignature != nil || tone.Music.Stems != nil || tone.Providers["librosa"].ElapsedMS != 700 || tone.Provenance["music.bpm"].Provider != "librosa" || len(tone.Provenance) != 1 {
		t.Fatalf("tone = %+v", tone)
	}

	// the beat grid with the structure, the stems with the vocals
	if st := got["struct"][0].(models.ResultStruct); st.Status != models.StatusSkipped || len(st.Structure) != 1 || len(st.Beats) != 2 || len(st.Downbeats) != 1 || *st.TimeSignature != "4/4" {
		t.Fatalf("struct = %+v", st)
	}

	if fp := got["fingerprint"][0].(models.ResultFingerprint); len(fp.Fingerprints) != 1 || fp.Fingerprints[0].Fingerprint != "AQAA" ||
		len(fp.Recognition) != 2 || fp.Recognition[0].Provider != "audd" || fp.Recognition[1].Method != models.MethodLyricsInference {
		t.Fatalf("fingerprint = %+v", fp)
	}

	// the words here, what the summary said about them in sum
	lyrics := got["lyrics"][0].(models.ResultLyrics)
	if lyrics.Lyrics.Text != "la la" || lyrics.Lyrics.Summary != "" || len(lyrics.Lyrics.Topics) != 0 || lyrics.Lyrics.Explicit != nil || lyrics.Stems["vocal_presence"] != 0.8 {
		t.Fatalf("lyrics = %+v", lyrics.Lyrics)
	}

	sum := got["sum"][0].(models.ResultSum)
	if sum.Summary.Description.Short != "a pop song" || sum.Summary.SearchText != "dreamy pop" ||
		sum.Lyrics == nil || sum.Lyrics.Summary != "about singing" || sum.Lyrics.Topics[0] != "joy" || !*sum.Lyrics.Explicit ||
		sum.Provenance["lyrics.summary"].Provider != "openai_summary" {
		t.Fatalf("sum = %+v lyrics = %+v", sum.Summary, sum.Lyrics)
	}

	if g := got["genres"][0].(models.ResultGenres); g.Genres.Primary != "pop" {
		t.Fatalf("genres = %+v", g)
	}
	if m := got["mood"][0].(models.ResultMood); m.Mood.Moods[0] != "dreamy" || m.Mood.Activities[0] != "night_drive" {
		t.Fatalf("mood = %+v", m)
	}
	if sim := got["similar"][0].(models.ResultSimilar); len(sim.Artists) != 1 || sim.Artists[0].Name != "Beach House" || sim.Tracks == nil {
		t.Fatalf("similar = %+v", sim)
	}

	// the audio vectors only: the text ones are not published
	if vec := got["vectors"][0].(models.ResultVectors); len(vec.Embeddings) != 1 || vec.Embeddings[0].Provider != "clap" {
		t.Fatalf("vectors = %+v", vec)
	}

	end := got["complete"][0].(models.ResultComplete)
	if end.Status != models.StatusPartial || end.Profile != "standard" || end.Cost.Total != 0.01 || string(end.Meta) != `{"k":"v"}` ||
		len(end.Parts) != 10 || end.Parts["struct"].Status != models.StatusSkipped || end.Parts["vectors"].Providers[0] != "clap" ||
		end.Providers["librosa"] == nil || end.Warnings[0] != "one" || end.Finished != 20 {
		t.Fatalf("complete = %+v", end)
	}
}

func TestSubscribeExactIDAndFailure(t *testing.T) {
	// a failed job: every part still comes, failed, with the error
	s := &service{fn: func(j *models.Job) *models.Result {
		return &models.Result{SchemaVersion: models.SchemaVersion, JobID: j.JobID, ID: j.ID, Status: models.StatusFailed,
			Warnings: []string{}, Errors: []*models.ProviderError{models.NewError(models.CodeInvalidAudio, "not audio", false, nil)}}
	}}
	c := start(t, s, nil)
	in := subscribeAll(t, c)

	// larger than a float64 holds exactly
	const big = int64(9007199254740993)
	if err := c.Send(context.Background(), client.NewJob(big, "https://storage.example.com/a.flac")); err != nil {
		t.Fatal(err)
	}

	got := in.wait(t, 11)

	tone := got["tone"][0].(models.ResultTone)
	if tone.ID != big || tone.Status != models.StatusFailed || len(tone.Errors) != 1 || tone.Errors[0].Code != models.CodeInvalidAudio || tone.Music != nil {
		t.Fatalf("tone = %+v", tone)
	}

	end := got["complete"][0].(models.ResultComplete)
	if end.ID != big || end.Status != models.StatusFailed || end.Errors[0].Message != "not audio" || end.Parts["base"].Status != models.StatusFailed {
		t.Fatalf("complete = %+v", end)
	}
}

func TestSubscribeLargePart(t *testing.T) {
	big := strings.Repeat("x", 4000)
	s := &service{fn: func(j *models.Job) *models.Result {
		r := report(j)
		r.Metadata = map[string]any{"big": big}
		return r
	}}
	c := start(t, s, func(n *config.NATS) { n.MaxPayload = 1500 })

	done := make(chan models.ResultFingerprint, 1)
	stop, err := c.SubscribeFingerprint(func(v models.ResultFingerprint) { done <- v })
	if err != nil {
		t.Fatal(err)
	}
	defer stop()

	if err := c.Send(context.Background(), client.NewJob(5, "https://storage.example.com/a.flac")); err != nil {
		t.Fatal(err)
	}

	select {
	case v := <-done:
		if v.ID != int64(5) || v.Object == nil || v.Metadata["big"] != big || len(v.Fingerprints) != 1 {
			t.Fatalf("the part was not read from the object store: object=%+v", v.Object)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("no fingerprint part")
	}
}

func TestSubscribeWithoutDurable(t *testing.T) {
	c := start(t, &service{fn: report}, nil)

	// only what is published while the subscription is open
	if err := c.Send(context.Background(), client.NewJob(1, "https://storage.example.com/a.flac")); err != nil {
		t.Fatal(err)
	}
	wait := collect(t, c, 1)
	wait()

	live, err := airnats.New(context.Background(), airnats.Config{URL: c.URL()})
	if err != nil {
		t.Fatal(err)
	}
	defer live.Close()

	done := make(chan models.ResultComplete, 4)
	stop, err := live.SubscribeComplete(func(v models.ResultComplete) { done <- v })
	if err != nil {
		t.Fatal(err)
	}
	defer stop()

	if err := c.Send(context.Background(), client.NewJob(2, "https://storage.example.com/b.flac")); err != nil {
		t.Fatal(err)
	}

	select {
	case v := <-done:
		if v.ID != int64(2) {
			t.Fatalf("the old job came: %v", v.ID)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("no complete part")
	}
}

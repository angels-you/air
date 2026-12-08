package models

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestParseID(t *testing.T) {
	cases := []struct {
		raw   string
		want  any
		valid bool
	}{
		{`12345`, int64(12345), true},
		{`-7`, int64(-7), true},
		{`9007199254740993`, int64(9007199254740993), true}, // not a float64
		{`18446744073709551615`, json.Number("18446744073709551615"), true},
		{`"track-1"`, "track-1", true},
		{`"01KREPORTER0001"`, "01KREPORTER0001", true},
		{`null`, nil, true},
		{``, nil, true},
		{`1.5`, 1.5, false},
		{`true`, true, false},
		{`{"a":1}`, nil, false},
	}

	for _, c := range cases {
		got := ParseID(json.RawMessage(c.raw))
		if c.valid && got != c.want {
			t.Fatalf("%s: %#v, want %#v", c.raw, got, c.want)
		}
		if ValidID(got) != c.valid {
			t.Fatalf("%s: valid = %v", c.raw, !c.valid)
		}

		// written back as it came
		if c.valid && c.raw != "" {
			data, _ := json.Marshal(struct {
				ID any `json:"id"`
			}{got})
			if string(data) != `{"id":`+c.raw+`}` {
				t.Fatalf("%s came back as %s", c.raw, data)
			}
		}
	}

	if ValidID(string(make([]byte, 257))) {
		t.Fatal("a long id is not valid")
	}
}

func TestIDSurvivesTheModels(t *testing.T) {
	var j Job
	if err := json.Unmarshal([]byte(`{"job_id":"a","id":9007199254740993,"url":"https://x/a.flac"}`), &j); err != nil {
		t.Fatal(err)
	}
	if j.ID != int64(9007199254740993) || !j.Options.Summary {
		t.Fatalf("job = %+v", j)
	}

	r := Result{JobID: "a", ID: j.ID, Status: StatusComplete}
	data, _ := json.Marshal(r)

	var back Result
	if err := json.Unmarshal(data, &back); err != nil || back.ID != j.ID || back.JobID != "a" {
		t.Fatalf("result id = %#v, %v", back.ID, err)
	}

	var p Progress
	if err := json.Unmarshal([]byte(`{"job_id":"a","id":"x-1","progress":5}`), &p); err != nil || p.ID != "x-1" || p.Progress != 5 {
		t.Fatalf("progress = %+v, %v", p, err)
	}
}

func TestMessagesAreTheCutsOfTheReport(t *testing.T) {
	yes, sent, bpm := true, "positive", 120.0
	four := "4/4"
	r := &Result{
		SchemaVersion: SchemaVersion, JobID: "a", ID: "x", Status: StatusComplete, ElapsedMS: 900,
		Music: &Music{
			BPM: &bpm, TimeSignature: &four, Beats: []float64{0.5, 1}, Downbeats: []float64{0.5},
			Rhythm: map[string]any{"onset_rate": 2.0}, Stems: map[string]any{"vocal_presence": 0.8},
		},
		Structure: []Section{{Start: 0, End: 5, Label: "intro"}},
		Lyrics:    &Lyrics{Available: true, Text: "la", Language: "en", Summary: "s", Topics: []string{"t"}, Sentiment: &sent, Explicit: &yes, Segments: []LyricsSegment{}},
		Summary: &Summary{
			Genres: SummaryGenres{Primary: "pop"}, Moods: []string{"calm"}, Seasons: []string{"summer"},
			Instruments: []string{"piano"}, SearchText: "calm pop", Language: "en",
		},
		Embeddings: []Embedding{{Type: EmbeddingAudioSegments}, {Type: EmbeddingLyrics}, {Type: EmbeddingAudio}},
		Providers:  map[string]*ProviderState{"whisper": {Status: StatusPartial}, "clap": {Status: StatusComplete}},
		Provenance: map[string]Provenance{
			"lyrics.text": {Provider: "whisper"}, "lyrics.summary": {Provider: "openai_summary"},
			"music.bpm": {Provider: "essentia"}, "music.rhythm.onset_rate": {Provider: "essentia"},
			"music.beats": {Provider: "allinone"}, "music.downbeats": {Provider: "allinone"}, "music.time_signature": {Provider: "allinone"},
			"music.stems": {Provider: "demucs"}, "structure": {Provider: "allinone"},
		},
		Parts: map[string]*PartState{
			"lyrics": {Status: StatusPartial, Providers: []string{"whisper"}},
			"struct": {Status: StatusComplete, Providers: []string{"allinone"}},
			"tone":   {Status: StatusComplete, Providers: []string{"essentia"}},
			"sum":    {Status: StatusComplete, Providers: []string{"openai_summary"}},
		},
		Large: true,
	}

	msgs := r.Messages()
	if len(msgs) != len(PartKeys) {
		t.Fatalf("messages = %d", len(msgs))
	}
	for i, m := range msgs {
		if m.Key != PartKeys[i] || m.Part != PartOf(m.Key) || m.Head().ID != "x" || m.Head().ElapsedMS != 900 {
			t.Fatalf("message %d = %+v %+v", i, m, m.Head())
		}
	}
	if r.Message("nothing") != nil {
		t.Fatal("an unknown key has no message")
	}

	// the words without the analysis, with their provider and provenance
	l := r.Message("lyrics").Body.(*ResultLyrics)
	if l.Status != StatusPartial || l.Lyrics.Text != "la" || l.Lyrics.Summary != "" || l.Lyrics.Sentiment != nil || len(l.Lyrics.Topics) != 0 ||
		l.Providers["whisper"] == nil || len(l.Providers) != 1 || len(l.Provenance) != 2 || l.Provenance["lyrics.text"].Provider != "whisper" ||
		l.Stems["vocal_presence"] != 0.8 || l.Provenance["music.stems"].Provider != "demucs" {
		t.Fatalf("lyrics = %+v %+v", l.PartHead, l.Lyrics)
	}

	// the tone without the grid and the stems; the grid with the structure
	tone := r.Message("tone").Body.(*ResultTone)
	if *tone.Music.BPM != 120 || tone.Music.Rhythm["onset_rate"] != 2.0 || tone.Music.TimeSignature != nil || tone.Music.Beats != nil || tone.Music.Downbeats != nil || tone.Music.Stems != nil ||
		len(tone.Provenance) != 2 || tone.Provenance["music.bpm"].Provider != "essentia" || tone.Provenance["music.rhythm.onset_rate"].Provider != "essentia" {
		t.Fatalf("tone = %+v %+v", tone.Music, tone.Provenance)
	}
	if data, _ := json.Marshal(tone); strings.Contains(string(data), "beats") || strings.Contains(string(data), "stems") || strings.Contains(string(data), "time_signature") {
		t.Fatalf("tone json = %s", data)
	}
	st := r.Message("struct").Body.(*ResultStruct)
	if len(st.Structure) != 1 || *st.TimeSignature != "4/4" || len(st.Beats) != 2 || len(st.Downbeats) != 1 || len(st.Provenance) != 4 || st.Provenance["music.beats"].Provider != "allinone" {
		t.Fatalf("struct = %+v", st)
	}
	if len(r.Music.Beats) != 2 || r.Music.Stems == nil {
		t.Fatal("the report was changed")
	}
	if r.Lyrics.Summary != "s" {
		t.Fatal("the report was changed")
	}

	// the analysis with the summary
	s := r.Message("sum").Body.(*ResultSum)
	if s.Lyrics == nil || s.Lyrics.Summary != "s" || *s.Lyrics.Sentiment != "positive" || s.Summary.Instruments[0] != "piano" || s.Summary.Language != "en" || s.Provenance["lyrics.summary"].Provider != "openai_summary" {
		t.Fatalf("sum = %+v", s)
	}

	// the summary in three parts, each field once
	g := r.Message("genres").Body.(*ResultGenres)
	m := r.Message("mood").Body.(*ResultMood)
	if g.Genres.Primary != "pop" || m.Mood.Moods[0] != "calm" || m.Mood.Seasons[0] != "summer" {
		t.Fatalf("genres = %+v mood = %+v", g.Genres, m.Mood)
	}
	fields := map[string]int{}
	for _, v := range []any{g.Genres, m.Mood, s.Summary} {
		data, _ := json.Marshal(v)
		var keys map[string]json.RawMessage
		json.Unmarshal(data, &keys)
		for k := range keys {
			fields[k]++
		}
	}
	whole, _ := json.Marshal(r.Summary)
	var keys map[string]json.RawMessage
	json.Unmarshal(whole, &keys)
	delete(keys, "genres") // the genres part is the block itself
	for k := range keys {
		if fields[k] != 1 {
			t.Fatalf("summary.%s is in %d parts", k, fields[k])
		}
	}

	// the vectors of the audio only, large through the object store; a
	// part without a state in a report that has states did not happen
	a := r.Message("vectors")
	if v := a.Body.(*ResultVectors); len(v.Embeddings) != 2 || v.Embeddings[0].Type != EmbeddingAudioSegments || v.Embeddings[1].Type != EmbeddingAudio || !a.Large || v.Status != StatusFailed {
		t.Fatalf("vectors = %+v", v)
	}

	// a job without a music block has an empty struct and lyrics part
	bare := (&Result{JobID: "b", Parts: map[string]*PartState{"struct": {Status: StatusSkipped}}}).Message("struct").Body.(*ResultStruct)
	if bare.Status != StatusSkipped || bare.Structure == nil || bare.Beats != nil {
		t.Fatalf("struct = %+v", bare)
	}

	// the end: the job status, every key, the providers
	end := r.Complete().Body.(*ResultComplete)
	if end.Part != PartComplete || end.Status != StatusComplete || len(end.Parts) != len(PartKeys) || end.Parts["base"].Status != StatusFailed || end.Parts["struct"].Status != StatusComplete || len(end.Providers) != 2 || end.Warnings == nil {
		t.Fatalf("complete = %+v", end)
	}

	// a stub keeps the ids and the state, not the data
	ref := &ObjectRef{Bucket: "b", Name: "n"}
	if h := a.Stub(ref); h.Object != ref || h.JobID != "a" || h.ID != "x" || h.Part != PartVectors || h.Providers != nil {
		t.Fatalf("stub = %+v", h)
	}

	// a report stored before the parts existed: the job status for all
	old := &Result{JobID: "o", Status: StatusPartial}
	if h := old.Message("tone").Head(); h.Status != StatusPartial {
		t.Fatalf("old report part = %+v", h)
	}
}

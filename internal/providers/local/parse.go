package local

import (
	"encoding/json"
	"math"
	"strings"

	"github.com/angels-you/air/models"
	"github.com/angels-you/air/services/structure"
)

// parse maps the worker answer into the typed outputs: tags, beats,
// structure, lyrics and embeddings. offset is the start of the analyzed
// window in the track: worker times are relative to its input.
func parse(r *models.ProviderResult, resp *Output, provider, sha string, offset float64) {
	out := r.Ensure()
	d := resp.Data

	// tags
	tags := &models.Tags{}
	scoreType, _ := d["score_type"].(string)
	tags.Genres = tagList(d["genres"], scoreType)
	tags.Subgenres = tagList(d["subgenres"], scoreType)
	tags.Moods = tagList(d["moods"], scoreType)
	tags.Instruments = tagList(d["instruments"], scoreType)
	tags.Vocals = tagList(d["vocals"], scoreType)
	tags.Activities = tagList(d["activities"], scoreType)
	tags.Eras = tagList(d["eras"], scoreType)
	tags.Other = tagList(d["tags"], scoreType)
	if !tags.Empty() {
		out.Tags = tags
	}

	// beats and downbeats in seconds of the track
	out.Beats = shift(floats(d["beats"]), offset)
	out.Downbeats = shift(floats(d["downbeats"]), offset)

	// structure
	if list, ok := d["structure"].([]any); ok {
		for _, item := range list {
			m, _ := item.(map[string]any)
			start, ok1 := num(m["start"])
			end, ok2 := num(m["end"])
			label, _ := m["label"].(string)
			if !ok1 || !ok2 || label == "" {
				continue
			}

			s := models.Section{Start: round3(start + offset), End: round3(end + offset), Label: structure.Type(label)}
			if c, ok := num(m["confidence"]); ok {
				s.Confidence = &c
			}
			out.Structure = append(out.Structure, s)
		}
	}

	// lyrics
	if l, ok := d["lyrics"].(map[string]any); ok {
		model := resp.LyricsModel
		if model == "" {
			model = resp.Model
		}
		out.Lyrics = lyrics(l, provider, model, offset)
	}

	// embeddings: the provider names the model, AIR the space
	for _, e := range resp.Embeddings {
		e.Provider = provider
		if e.Model == "" {
			e.Model = resp.Model
		}
		if e.Version == "" {
			e.Version = resp.Version
		}
		e.SourceHash = sha
		if e.Segment != nil {
			e.Segment.Start = round3(e.Segment.Start + offset)
			e.Segment.End = round3(e.Segment.End + offset)
		}
		out.Embeddings = append(out.Embeddings, e)
	}
}

// lyrics maps the transcription of whisper.
func lyrics(m map[string]any, provider, model string, offset float64) *models.Lyrics {
	l := &models.Lyrics{Provider: provider, Model: model}
	l.Text, _ = m["text"].(string)
	l.Text = strings.TrimSpace(l.Text)
	l.Language, _ = m["language"].(string)
	l.Available = l.Text != ""

	if v, ok := num(m["language_probability"]); ok {
		l.LanguageProb = &v
	}

	if v, ok := num(m["confidence"]); ok {
		l.Confidence = &v
	}

	if l.Language != "" {
		l.Languages = []string{l.Language}
	}

	segs, _ := m["segments"].([]any)
	for _, item := range segs {
		s, _ := item.(map[string]any)
		start, ok1 := num(s["start"])
		end, ok2 := num(s["end"])
		text, _ := s["text"].(string)
		if !ok1 || !ok2 || strings.TrimSpace(text) == "" {
			continue
		}

		seg := models.LyricsSegment{Start: round3(start + offset), End: round3(end + offset), Text: strings.TrimSpace(text)}
		words, _ := s["words"].([]any)
		for _, w := range words {
			wm, _ := w.(map[string]any)
			ws, ok1 := num(wm["start"])
			we, ok2 := num(wm["end"])
			word, _ := wm["word"].(string)
			if !ok1 || !ok2 {
				continue
			}

			lw := models.LyricsWord{Start: round3(ws + offset), End: round3(we + offset), Word: strings.TrimSpace(word)}
			if p, ok := num(wm["probability"]); ok {
				lw.Probability = &p
			}
			seg.Words = append(seg.Words, lw)
		}

		l.Segments = append(l.Segments, seg)
	}

	return l
}

// tagList reads [{"label": .., "score": ..}].
func tagList(v any, scoreType string) []models.Tag {
	list, ok := v.([]any)
	if !ok {
		return nil
	}

	var out []models.Tag
	for _, item := range list {
		switch x := item.(type) {
		case string:
			out = append(out, models.Tag{Label: x})
		case map[string]any:
			label, _ := x["label"].(string)
			if label == "" {
				continue
			}

			t := models.Tag{Label: label, ScoreType: scoreType}
			if s, ok := num(x["score"]); ok {
				t.Score = &s
			}
			out = append(out, t)
		}
	}

	return out
}

// floats reads a list of numbers.
func floats(v any) []float64 {
	list, ok := v.([]any)
	if !ok {
		return nil
	}

	out := make([]float64, 0, len(list))
	for _, item := range list {
		if f, ok := num(item); ok {
			out = append(out, f)
		}
	}

	return out
}

// shift adds offset to every time.
func shift(list []float64, offset float64) []float64 {
	for i := range list {
		list[i] = round3(list[i] + offset)
	}

	return list
}

// num reads a finite number.
func num(v any) (float64, bool) {
	var f float64
	switch x := v.(type) {
	case float64:
		f = x
	case json.Number:
		var err error
		f, err = x.Float64()
		if err != nil {
			return 0, false
		}
	case int:
		f = float64(x)
	default:
		return 0, false
	}

	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}

	return f, true
}

// round3 rounds to milliseconds.
func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

package schema

import (
	"encoding/json"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/angels-you/air/models"
)

func load(t *testing.T, name string) *Schema {
	t.Helper()
	s, err := Load(filepath.Join("..", "..", "schemas", name))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// validSummary matches schemas/music_summary.json.
func validSummary() map[string]any {
	e := []string{}
	s := models.Summary{
		Title:       "Test Tone",
		Description: models.Descriptions{Short: "s", Medium: "m", Long: "l", Editorial: "e", Production: "p", Vibe: "v"},
		Genres:      models.SummaryGenres{Primary: "experimental", Secondary: e, Related: e},
		Moods:       e, Emotions: e, Themes: e, Instruments: e, Textures: e, Influences: e, Eras: e,
		Vocals:     models.Vocals{Styles: e, Languages: e},
		Production: models.Production{Style: e, Character: e, Arrangement: e, Effects: e},
		Activities: e, Situations: e, Seasons: e, TimeOfDay: e, AudienceHypotheses: e, PlaylistTags: e, SearchTags: e,
		Highlights: e, Strengths: e, Uncertainties: e, Contradictions: e, SearchText: "sine tone",
		SimilarArtists: []models.SummarySimilarArtist{{Name: "Nobody", Reason: "test"}},
		SimilarTracks:  []models.SummarySimilarTrack{}, Language: "en",
	}
	data, _ := json.Marshal(s)
	var out map[string]any
	json.Unmarshal(data, &out)

	// the model always answers these keys; the published type omits them when empty
	if _, ok := out["similar_tracks"]; !ok {
		out["similar_tracks"] = []any{}
	}
	if _, ok := out["lyrics"]; !ok {
		out["lyrics"] = nil
	}
	return out
}

func TestMusicSummaryValid(t *testing.T) {
	s := load(t, "music_summary.json")
	if err := s.ValidateValue(validSummary()); err != nil {
		t.Fatalf("valid summary rejected: %v", err)
	}
	if s.Version() == "" || len(s.SHA256()) != 64 {
		t.Errorf("version %q sha %q", s.Version(), s.SHA256())
	}
	raw := s.Raw()
	if _, ok := raw["$schema"]; ok {
		t.Error("Raw keeps $schema")
	}
	if _, ok := raw["version"]; ok {
		t.Error("Raw keeps version")
	}
}

func TestMusicSummaryInvalid(t *testing.T) {
	s := load(t, "music_summary.json")

	cases := map[string]func(m map[string]any){
		"missing required":        func(m map[string]any) { delete(m, "title") },
		"missing nested required": func(m map[string]any) { delete(m["description"].(map[string]any), "short") },
		"extra property":          func(m map[string]any) { m["score"] = 0.9 },
		"extra nested property":   func(m map[string]any) { m["genres"].(map[string]any)["confidence"] = 1 },
		"wrong type":              func(m map[string]any) { m["title"] = 42 },
		"wrong array item":        func(m map[string]any) { m["moods"] = []any{"calm", 3} },
		"object for array":        func(m map[string]any) { m["moods"] = map[string]any{} },
		"extra in array item": func(m map[string]any) {
			m["similar_artists"] = []any{map[string]any{"name": "x", "reason": "y", "score": 0.9}}
		},
	}

	for name, mut := range cases {
		m := validSummary()
		mut(m)
		err := s.ValidateValue(m)
		if err == nil {
			t.Errorf("%s: accepted", name)
			continue
		}
		data, _ := json.Marshal(m)
		if e := s.ValidateJSON(data); e == nil {
			t.Errorf("%s: ValidateJSON accepted", name)
		} else if _, ok := e.(Errors); !ok {
			t.Errorf("%s: error type %T", name, e)
		}
	}

	if err := s.ValidateJSON([]byte(`{not json`)); err == nil {
		t.Error("invalid json accepted")
	}
}

func TestValidatorKeywords(t *testing.T) {
	s, err := Parse([]byte(`{
	  "type": "object",
	  "$defs": {"pos": {"type": "integer", "minimum": 1, "maximum": 10}},
	  "properties": {
	    "n":    {"$ref": "#/$defs/pos"},
	    "e":    {"enum": ["a", "b"]},
	    "c":    {"const": "x"},
	    "p":    {"type": "string", "pattern": "^[a-z]+$", "minLength": 2, "maxLength": 4},
	    "l":    {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 2},
	    "u":    {"anyOf": [{"type": "string"}, {"type": "null"}]},
	    "m":    {"type": "object", "additionalProperties": {"type": "boolean"}},
	    "t":    {"type": ["string", "null"]}
	  },
	  "required": ["n"],
	  "additionalProperties": false
	}`))
	if err != nil {
		t.Fatal(err)
	}

	valid := []string{
		`{"n": 5}`,
		`{"n": 1, "e": "b", "c": "x", "p": "abc", "l": [1.5], "u": null, "m": {"a": true}, "t": null}`,
		`{"n": 10, "u": "s", "t": "s"}`,
	}
	for _, doc := range valid {
		if err := s.ValidateJSON([]byte(doc)); err != nil {
			t.Errorf("%s: %v", doc, err)
		}
	}

	invalid := []string{
		`{}`,
		`{"n": 0}`,
		`{"n": 11}`,
		`{"n": 1.5}`,
		`{"n": "1"}`,
		`{"n": 1, "e": "c"}`,
		`{"n": 1, "c": "y"}`,
		`{"n": 1, "p": "ABC"}`,
		`{"n": 1, "p": "a"}`,
		`{"n": 1, "p": "abcde"}`,
		`{"n": 1, "l": []}`,
		`{"n": 1, "l": [1, 2, 3]}`,
		`{"n": 1, "l": ["x"]}`,
		`{"n": 1, "u": 3}`,
		`{"n": 1, "m": {"a": "yes"}}`,
		`{"n": 1, "t": 3}`,
		`{"n": 1, "zzz": 1}`,
		`[]`,
	}
	for _, doc := range invalid {
		if err := s.ValidateJSON([]byte(doc)); err == nil {
			t.Errorf("%s: accepted", doc)
		}
	}

	err = s.ValidateJSON([]byte(`{"n": 0, "zzz": 1}`))
	if err == nil || !strings.Contains(err.Error(), "$") {
		t.Errorf("errors carry paths: %v", err)
	}
	if len(err.(Errors)) < 2 {
		t.Errorf("every violation listed: %v", err)
	}
}

// strict checks the OpenAI strict mode rules: every object closes its
// properties and requires all of them, recursively.
func strict(t *testing.T, s any, path string) {
	switch x := s.(type) {
	case map[string]any:
		if props, ok := x["properties"].(map[string]any); ok || x["type"] == "object" || hasType(x["type"], "object") {
			if ap, ok := x["additionalProperties"].(bool); !ok || ap {
				t.Errorf("%s: additionalProperties must be false", path)
			}

			keys := make([]string, 0, len(props))
			for k := range props {
				keys = append(keys, k)
			}
			sort.Strings(keys)

			var req []string
			if list, ok := x["required"].([]any); ok {
				for _, r := range list {
					req = append(req, r.(string))
				}
			}
			sort.Strings(req)

			if !slices.Equal(keys, req) {
				t.Errorf("%s: required %v != properties %v", path, req, keys)
			}
		}

		for k, v := range x {
			switch k {
			case "properties":
				for name, p := range v.(map[string]any) {
					strict(t, p, path+".properties."+name)
				}
			case "items", "$defs", "definitions", "additionalProperties":
				if m, ok := v.(map[string]any); ok {
					if k == "$defs" || k == "definitions" {
						for name, d := range m {
							strict(t, d, path+"."+k+"."+name)
						}
					} else {
						strict(t, m, path+"."+k)
					}
				}
			case "anyOf", "oneOf", "allOf":
				for i, item := range v.([]any) {
					strict(t, item, path+"."+k+"["+string(rune('0'+i))+"]")
				}
			}
		}
	}
}

func hasType(v any, name string) bool {
	list, ok := v.([]any)
	if !ok {
		return false
	}
	for _, x := range list {
		if x == name {
			return true
		}
	}
	return false
}

func TestStrictModeCompatible(t *testing.T) {
	for _, name := range []string{"music_summary.json", "audio_analysis.json"} {
		t.Run(name, func(t *testing.T) {
			s := load(t, name)
			raw := s.Raw()
			if raw["type"] != "object" {
				t.Errorf("root type = %v", raw["type"])
			}
			strict(t, raw, "$")
		})
	}
}

func TestOtherSchemasParse(t *testing.T) {
	for _, name := range []string{"job.json", "result.json", "provider_result.json"} {
		load(t, name)
	}

	job := load(t, "job.json")
	if err := job.ValidateJSON([]byte(`{"job_id":"01KREPORTER0001","id":12345,"uid":1001,"url":"https://storage.example.com/song.flac","ext":"flac","mime":"audio/flac","size":35485760,"artist":"TFNY","title":"It's All Right","album":"","isrc":"","unreleased":true,"created":1796280000,"options":{"profile":"standard","providers":[],"exclude":[],"technical":true,"summary":true,"lyrics":true,"structure":true,"similar_artists":true,"similar_tracks":true,"audio_embeddings":true,"text_embeddings":true,"fingerprint":true,"raw":false,"max_cost":0.1},"meta":{}}`)); err != nil {
		t.Errorf("spec example job rejected: %v", err)
	}
	if err := job.ValidateJSON([]byte(`{"id":"x"}`)); err == nil {
		t.Error("invalid job accepted")
	}
}

// TestResultEmbeddingInput: an embedding of the report may say the model
// heard the condensed version of the track, and nothing else there.
func TestResultEmbeddingInput(t *testing.T) {
	raw := load(t, "result.json").Raw()
	items := raw["properties"].(map[string]any)["embeddings"].(map[string]any)["items"]

	data, err := json.Marshal(items)
	if err != nil {
		t.Fatal(err)
	}

	s, err := Parse(data)
	if err != nil {
		t.Fatal(err)
	}

	for body, valid := range map[string]bool{
		`{"type":"audio","provider":"clap","model":"m","dimensions":2,"vector":[1,0]}`:                     true,
		`{"type":"audio","provider":"clap","model":"m","dimensions":2,"vector":[1,0],"input":"condensed"}`: true,
		`{"type":"audio","provider":"clap","model":"m","dimensions":2,"vector":[1,0],"input":"half"}`:      false,
	} {
		if err := s.ValidateJSON([]byte(body)); (err == nil) != valid {
			t.Errorf("%s: %v", body, err)
		}
	}
}

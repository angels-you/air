package multimodal

import (
	"strings"
	"testing"
)

// TestInstructionsCarryTheSchema: the audio models get the schema in the
// prompt, since they take no structured output parameter.
func TestInstructionsCarryTheSchema(t *testing.T) {
	kit, err := LoadKit("../../../prompts/audio_analysis.md", "../../../schemas/audio_analysis.json")
	if err != nil {
		t.Fatal(err)
	}

	text := kit.Instructions("de")
	for _, want := range []string{"language with code: de", `"required"`, `"lyrics_language"`, `"energy_level"`} {
		if !strings.Contains(text, want) {
			t.Fatalf("missing %s", want)
		}
	}

	if strings.Contains((&Kit{Prompt: "p"}).Instructions(""), "JSON Schema") {
		t.Fatal("no schema, no schema text")
	}
}

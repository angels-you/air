package models

import (
	"encoding/json"
	"strings"
	"testing"
)

// TestStoredRecognition covers paid provider results and retained NATS messages.
func TestStoredRecognition(t *testing.T) {
	for _, tc := range []struct {
		raw  string
		want int
	}{
		{raw: `null`},
		{raw: `{}`},
		{raw: `{"matched":false}`},
		{raw: `{"matched":true,"title":"T","provider":"audd"}`, want: 1},
		{raw: `{"matched":true,"matches":[{"matched":false},{"matched":true,"title":"T","provider":"audd"}]}`, want: 1},
		{raw: `[{"matched":true,"title":"T","provider":"audd","method":"audio_fingerprint"},{"matched":true,"provider":"openai_lyrics","method":"lyrics_inference"}]`, want: 2},
	} {
		data := []byte(`{"part":"fingerprint","job_id":"j","id":9007199254740993,"recognition":` + tc.raw + `}`)
		var out Outputs
		if err := json.Unmarshal(data, &out); err != nil || len(out.Recognition) != tc.want {
			t.Fatalf("stored provider: %s, %v", data, err)
		}
		var fp ResultFingerprint
		if err := json.Unmarshal(data, &fp); err != nil || fp.ID != int64(9007199254740993) || len(fp.Recognition) != tc.want {
			t.Fatalf("fingerprint: %+v, %v", fp, err)
		}
		if tc.want > 0 && (fp.Recognition[0].Method != MethodAudioFingerprint || fp.Recognition[0].Title != "T") {
			t.Fatalf("audio candidate: %+v", fp.Recognition[0])
		}
		encoded, err := json.Marshal(fp)
		if err != nil || !strings.Contains(string(encoded), `"recognition":[`) || strings.Contains(string(encoded), `"matches":`) {
			t.Fatalf("format: %s, %v", encoded, err)
		}
	}
}

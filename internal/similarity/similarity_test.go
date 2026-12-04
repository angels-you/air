package similarity

import (
	"fmt"
	"slices"
	"testing"

	"github.com/angels-you/air/models"
)

func f(v float64) *float64 { return &v }
func s(v string) *string   { return &v }

func TestNormalize(t *testing.T) {
	cases := map[string]string{
		"The Beatles":         "beatles",
		"  BEYONCÉ ":          "beyonce",
		"Simon & Garfunkel":   "simon and garfunkel",
		"Simon and Garfunkel": "simon and garfunkel",
		"AC/DC":               "ac dc",
		"Sigur Rós":           "sigur ros",
		"Guns N' Roses":       "guns n roses",
		"":                    "",
		"The":                 "the",
	}

	for in, want := range cases {
		if got := Normalize(in); got != want {
			t.Errorf("Normalize(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestStrengthOrder(t *testing.T) {
	order := []string{
		models.MethodAudioSimilarity,
		models.MethodEmbeddingSimilarity,
		models.MethodCatalogRecommendation,
		models.MethodMetadataSimilarity,
		models.MethodStyleInference,
		"unknown",
	}

	for i := 1; i < len(order); i++ {
		if strength(order[i-1]) <= strength(order[i]) {
			t.Errorf("strength(%s) must be above strength(%s)", order[i-1], order[i])
		}
	}
}

func TestArtistsDedupe(t *testing.T) {
	gpt := []models.SimilarArtist{
		{Name: "Beach House", Method: models.MethodStyleInference, Provider: "openai_summary", Reason: "dreamy", Score: f(0.9), ScoreType: s("made_up")},
		{Name: "Cocteau Twins", Method: models.MethodStyleInference, Provider: "openai_summary"},
		{Name: "TFNY", Method: models.MethodStyleInference, Provider: "openai_summary"}, // the artist itself
	}
	catalog := []models.SimilarArtist{
		{Name: "beach house", Method: models.MethodCatalogRecommendation, Provider: "lastfm", Score: f(0.8), ScoreType: s("match"), IDs: map[string]string{"musicbrainz": "mb-1"}},
		{Name: "Slowdive", Method: models.MethodCatalogRecommendation, Provider: "lastfm", Score: f(0.5), ScoreType: s("match")},
	}
	audio := []models.SimilarArtist{
		// same id, different spelling: merged by id
		{Name: "Beach House (band)", Method: models.MethodAudioSimilarity, Provider: "cyanite", Score: f(0.7), IDs: map[string]string{"musicbrainz": "mb-1", "spotify": "sp-1"}},
		{Name: "  ", Method: models.MethodAudioSimilarity, Provider: "cyanite"},
	}

	out := Artists([][]models.SimilarArtist{gpt, catalog, audio}, "tfny", 0)

	names := []string{}
	for _, a := range out {
		names = append(names, a.Name)
	}
	if len(out) != 3 {
		t.Fatalf("Artists = %v", names)
	}

	bh := out[0]
	if bh.Method != models.MethodAudioSimilarity || bh.Provider != "cyanite" {
		t.Errorf("strongest evidence first: %+v", bh)
	}
	if !slices.Equal(bh.Providers, []string{"openai_summary", "lastfm", "cyanite"}) {
		t.Errorf("providers of the merged artist = %v", bh.Providers)
	}
	if bh.IDs["musicbrainz"] != "mb-1" || bh.IDs["spotify"] != "sp-1" {
		t.Errorf("ids of the merged artist = %v", bh.IDs)
	}
	if bh.Reason != "dreamy" {
		t.Errorf("reason taken from the weaker entry when missing: %q", bh.Reason)
	}

	if out[1].Name != "Slowdive" {
		t.Errorf("catalog before style_inference: %v", names)
	}

	ct := out[2]
	if ct.Name != "Cocteau Twins" || ct.Method != models.MethodStyleInference {
		t.Errorf("style_inference last: %+v", ct)
	}
	if ct.Score != nil || ct.ScoreType != nil {
		t.Error("style_inference artist has a score")
	}
	if ct.IDs == nil {
		t.Error("ids must be an empty map, not nil")
	}
}

func TestArtistsStyleInferenceNeverScored(t *testing.T) {
	out := Artists([][]models.SimilarArtist{{
		{Name: "A", Method: models.MethodStyleInference, Provider: "openai_summary", Score: f(0.99), ScoreType: s("similarity")},
	}}, "", 0)

	if out[0].Score != nil || out[0].ScoreType != nil {
		t.Errorf("model score kept: %+v", out[0])
	}
}

func TestArtistsLimitAndScoreOrder(t *testing.T) {
	var list []models.SimilarArtist
	for i := 0; i < 30; i++ {
		list = append(list, models.SimilarArtist{Name: fmt.Sprintf("Artist %d", i), Method: models.MethodAudioSimilarity, Provider: "aims", Score: f(float64(i) / 100)})
	}

	out := Artists([][]models.SimilarArtist{list}, "", 5)
	if len(out) != 5 {
		t.Fatalf("limit: %d", len(out))
	}
	if out[0].Name != "Artist 29" || out[4].Name != "Artist 25" {
		t.Errorf("score order: %s .. %s", out[0].Name, out[4].Name)
	}
}

func TestTracks(t *testing.T) {
	gpt := []models.SimilarTrack{
		{Artist: "Beach House", Title: "Space Song", Method: models.MethodStyleInference, Provider: "openai_summary", Reason: "mood", Score: f(1)},
		{Artist: "Nobody", Title: "", Method: models.MethodStyleInference, Provider: "openai_summary"},
	}
	catalog := []models.SimilarTrack{
		{Artist: "The Beach House", Title: "Space song", Method: models.MethodCatalogRecommendation, Provider: "musicbrainz", Verified: true, ISRC: "usabc1500001", IDs: map[string]string{"musicbrainz": "rec-1"}},
	}
	audio := []models.SimilarTrack{
		{Artist: "BH", Title: "Space Song (Remaster)", ISRC: "USABC1500001", Method: models.MethodAudioSimilarity, Provider: "cyanite", Score: f(0.8), Links: map[string]string{"spotify": "https://open.spotify.com/x"}},
		{Artist: "Other", Title: "Other", Method: models.MethodEmbeddingSimilarity, Provider: "aims", Score: f(0.9)},
	}

	out := Tracks([][]models.SimilarTrack{gpt, catalog, audio}, 20)
	if len(out) != 2 {
		t.Fatalf("Tracks = %+v", out)
	}

	st := out[0]
	if st.Method != models.MethodAudioSimilarity || st.Provider != "cyanite" {
		t.Errorf("strongest first: %+v", st)
	}
	if !st.Verified {
		t.Error("verified must survive the merge")
	}
	if st.IDs["musicbrainz"] != "rec-1" || st.Links["spotify"] == "" || st.Reason != "mood" {
		t.Errorf("merged fields: %+v", st)
	}
	if !slices.Equal(st.Providers, []string{"openai_summary", "musicbrainz", "cyanite"}) {
		t.Errorf("providers = %v", st.Providers)
	}
	if out[1].Title != "Other" {
		t.Errorf("second = %+v", out[1])
	}

	var many []models.SimilarTrack
	for i := 0; i < 40; i++ {
		many = append(many, models.SimilarTrack{Artist: "A", Title: fmt.Sprint("T", i), Method: models.MethodStyleInference, Provider: "openai_summary", Score: f(0.5)})
	}
	got := Tracks([][]models.SimilarTrack{many}, 20)
	if len(got) != 20 {
		t.Errorf("limit 20: %d", len(got))
	}
	for _, x := range got {
		if x.Score != nil || x.IDs == nil || x.Links == nil {
			t.Fatalf("style_inference track: %+v", x)
		}
	}
}

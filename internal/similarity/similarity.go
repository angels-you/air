// Package similarity merges similar artists and tracks from several
// providers: deduplicated by confirmed identifiers, then by normalized
// names, keeping the strongest evidence. Acoustic results and model
// suggestions stay marked by their method; a model never gets a score.
package similarity

import (
	"sort"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"

	"github.com/angels-you/air/models"
)

// strength orders the methods: measured similarity first, model
// suggestions last.
func strength(method string) int {
	switch method {
	case models.MethodAudioSimilarity:
		return 5
	case models.MethodEmbeddingSimilarity:
		return 4
	case models.MethodCatalogRecommendation:
		return 3
	case models.MethodMetadataSimilarity:
		return 2
	case models.MethodStyleInference:
		return 1
	}

	return 0
}

// Normalize is a name for comparison: lower case, no accents, no
// punctuation, "the " and "&"/"and" folded, spaces collapsed.
func Normalize(s string) string {
	s = norm.NFKD.String(strings.ToLower(strings.TrimSpace(s)))

	var b strings.Builder
	space := false
	for _, r := range s {
		switch {
		case unicode.Is(unicode.Mn, r):
			continue
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			b.WriteRune(r)
			space = false
		case r == '&':
			if !space {
				b.WriteRune(' ')
			}
			b.WriteString("and ")
			space = true
		default:
			if !space {
				b.WriteRune(' ')
				space = true
			}
		}
	}

	out := strings.Join(strings.Fields(b.String()), " ")
	out = strings.TrimPrefix(out, "the ")
	return out
}

// artistKey is the identity of an artist: a confirmed id first.
func artistKey(a models.SimilarArtist) []string {
	var keys []string
	for _, k := range []string{"musicbrainz", "spotify", "apple", "discogs"} {
		if v := strings.TrimSpace(a.IDs[k]); v != "" {
			keys = append(keys, k+":"+v)
		}
	}

	if n := Normalize(a.Name); n != "" {
		keys = append(keys, "name:"+n)
	}

	return keys
}

// Artists merges the lists, strongest evidence first, at most limit.
func Artists(lists [][]models.SimilarArtist, exclude string, limit int) []models.SimilarArtist {
	var out []models.SimilarArtist
	index := map[string]int{}
	skip := Normalize(exclude)

	for _, list := range lists {
		for _, a := range list {
			if strings.TrimSpace(a.Name) == "" || (skip != "" && Normalize(a.Name) == skip) {
				continue
			}

			if a.IDs == nil {
				a.IDs = map[string]string{}
			}

			// the model never scores
			if a.Method == models.MethodStyleInference {
				a.Score, a.ScoreType = nil, nil
			}

			keys := artistKey(a)
			at := -1
			for _, k := range keys {
				if i, ok := index[k]; ok {
					at = i
					break
				}
			}

			if at < 0 {
				a.Providers = []string{a.Provider}
				out = append(out, a)
				at = len(out) - 1
			} else {
				out[at] = mergeArtist(out[at], a)
			}

			for _, k := range artistKey(out[at]) {
				index[k] = at
			}
		}
	}

	sort.SliceStable(out, func(i, j int) bool {
		si, sj := strength(out[i].Method), strength(out[j].Method)
		if si != sj {
			return si > sj
		}

		return score(out[i].Score) > score(out[j].Score)
	})

	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}

	return out
}

// mergeArtist keeps the stronger entry and adds what the other knows.
func mergeArtist(have, add models.SimilarArtist) models.SimilarArtist {
	keep, other := have, add
	if strength(add.Method) > strength(have.Method) {
		keep, other = add, have
		keep.Providers = have.Providers
	}

	keep.Providers = appendOnce(keep.Providers, add.Provider)
	if keep.Reason == "" {
		keep.Reason = other.Reason
	}

	if keep.IDs == nil {
		keep.IDs = map[string]string{}
	}

	for k, v := range other.IDs {
		if _, ok := keep.IDs[k]; !ok && v != "" {
			keep.IDs[k] = v
		}
	}

	return keep
}

// trackKey is the identity of a track.
func trackKey(t models.SimilarTrack) []string {
	var keys []string
	if isrc := strings.ToUpper(strings.TrimSpace(t.ISRC)); isrc != "" {
		keys = append(keys, "isrc:"+isrc)
	}

	for _, k := range []string{"musicbrainz", "spotify", "apple"} {
		if v := strings.TrimSpace(t.IDs[k]); v != "" {
			keys = append(keys, k+":"+v)
		}
	}

	if a, n := Normalize(t.Artist), Normalize(t.Title); n != "" {
		keys = append(keys, "name:"+a+"|"+n)
	}

	return keys
}

// Tracks merges the lists, strongest evidence first, at most limit.
func Tracks(lists [][]models.SimilarTrack, limit int) []models.SimilarTrack {
	var out []models.SimilarTrack
	index := map[string]int{}

	for _, list := range lists {
		for _, t := range list {
			if strings.TrimSpace(t.Title) == "" {
				continue
			}

			if t.IDs == nil {
				t.IDs = map[string]string{}
			}
			if t.Links == nil {
				t.Links = map[string]string{}
			}

			if t.Method == models.MethodStyleInference {
				t.Score, t.ScoreType = nil, nil
			}

			at := -1
			for _, k := range trackKey(t) {
				if i, ok := index[k]; ok {
					at = i
					break
				}
			}

			if at < 0 {
				t.Providers = []string{t.Provider}
				out = append(out, t)
				at = len(out) - 1
			} else {
				out[at] = mergeTrack(out[at], t)
			}

			for _, k := range trackKey(out[at]) {
				index[k] = at
			}
		}
	}

	sort.SliceStable(out, func(i, j int) bool {
		si, sj := strength(out[i].Method), strength(out[j].Method)
		if si != sj {
			return si > sj
		}

		return score(out[i].Score) > score(out[j].Score)
	})

	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}

	return out
}

// mergeTrack keeps the stronger entry; verified once any catalog says so.
func mergeTrack(have, add models.SimilarTrack) models.SimilarTrack {
	keep, other := have, add
	if strength(add.Method) > strength(have.Method) {
		keep, other = add, have
		keep.Providers = have.Providers
	}

	keep.Providers = appendOnce(keep.Providers, add.Provider)
	keep.Verified = keep.Verified || other.Verified

	if keep.Reason == "" {
		keep.Reason = other.Reason
	}
	if keep.ISRC == "" {
		keep.ISRC = other.ISRC
	}
	if keep.Album == "" {
		keep.Album = other.Album
	}

	for k, v := range other.IDs {
		if _, ok := keep.IDs[k]; !ok && v != "" {
			keep.IDs[k] = v
		}
	}

	for k, v := range other.Links {
		if _, ok := keep.Links[k]; !ok && v != "" {
			keep.Links[k] = v
		}
	}

	return keep
}

// score is a sortable score; unknown last.
func score(s *float64) float64 {
	if s == nil {
		return -1
	}

	return *s
}

// appendOnce appends s when missing.
func appendOnce(list []string, s string) []string {
	for _, x := range list {
		if x == s {
			return list
		}
	}

	return append(list, s)
}

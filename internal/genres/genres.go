// Package genres reads the Music Angels genre reference
// (prompts/refgenres.txt): the only genres a report may name. The file is
// the source of the genre enum, one genre per line:
//
//	pop                //iota=1 title{Pop} #root r1{100,200} a1{Madonna}
//	pop.synth          //title{Synth Pop} r1{5,208}
//
// The key before "//" is what the summary returns; a key with dots is a
// subgenre of the key before its last dot. The number of a genre is its
// iota, or the number of the line before plus one. title{} is the name
// shown to the model. #root marks a genre family: the primary genre of a
// track is always one of them. The other marks (r1{}, spotify{}, apple{},
// a1{}) belong to the catalog and are not read here.
package genres

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
)

// Limits of a strict structured output schema of OpenAI: the keys are one
// enum of it.
const (
	MaxGenres   = 1000
	MaxKeyBytes = 15000
)

// Genre is one line of the reference.
type Genre struct {
	Key   string
	ID    int
	Title string
	Root  bool // #root: a genre family, a value of the primary genre
}

// Reference is the parsed file.
type Reference struct {
	List   []Genre
	SHA256 string

	ids map[string]int
}

var (
	reLine   = regexp.MustCompile(`^([a-z0-9_]+(?:\.[a-z0-9_]+)*)\s*//(.*)$`)
	reNumber = regexp.MustCompile(`\biota=(\d+)`)
	reTitle  = regexp.MustCompile(`\btitle\{([^}]*)\}`)
	reRoot   = regexp.MustCompile(`(^|\s)#root(\s|$)`)
)

// Load reads the reference file.
func Load(path string) (*Reference, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("genres: %w", err)
	}

	return Parse(data)
}

// Parse reads the reference. Every problem of the file is an error with
// its line: a genre that is silently lost would be a genre no track gets.
func Parse(data []byte) (*Reference, error) {
	sum := sha256.Sum256(data)
	a := &Reference{SHA256: hex.EncodeToString(sum[:]), ids: map[string]int{}}

	used := map[int]string{}
	id, size := 0, 0

	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(make([]byte, 64*1024), 1024*1024)

	for n := 1; sc.Scan(); n++ {
		text := strings.TrimSpace(sc.Text())
		if text == "" || strings.HasPrefix(text, "//") || strings.HasPrefix(text, "package ") {
			continue
		}

		m := reLine.FindStringSubmatch(text)
		if m == nil {
			return nil, fmt.Errorf("genres: line %d is not `key //title{Name}`", n)
		}

		key, meta := m[1], m[2]

		id++
		if i := reNumber.FindStringSubmatch(meta); i != nil {
			id, _ = strconv.Atoi(i[1])
		}

		switch {
		case id < 1 || id > math.MaxInt16:
			return nil, fmt.Errorf("genres: line %d: the number %d of %s does not fit int16", n, id, key)
		case a.ids[key] != 0:
			return nil, fmt.Errorf("genres: line %d: %s is listed twice", n, key)
		case used[id] != "":
			return nil, fmt.Errorf("genres: line %d: %s has the number %d of %s", n, key, id, used[id])
		}

		g := Genre{Key: key, ID: id, Title: key, Root: reRoot.MatchString(meta)}
		if t := reTitle.FindStringSubmatch(meta); t != nil && strings.TrimSpace(t[1]) != "" {
			g.Title = strings.TrimSpace(t[1])
		}

		a.List = append(a.List, g)
		a.ids[key], used[id] = id, key
		size += len(key)
	}

	err := sc.Err()
	if err != nil {
		return nil, fmt.Errorf("genres: %w", err)
	}

	switch {
	case len(a.List) == 0:
		return nil, fmt.Errorf("genres: the reference has no genres")
	case len(a.List) > MaxGenres:
		return nil, fmt.Errorf("genres: %d genres, a response schema takes %d", len(a.List), MaxGenres)
	case size > MaxKeyBytes:
		return nil, fmt.Errorf("genres: the keys are %d characters together, a response schema takes %d", size, MaxKeyBytes)
	}

	return a, nil
}

// Keys in the order of the file.
func (a *Reference) Keys() []string {
	out := make([]string, len(a.List))
	for i, g := range a.List {
		out[i] = g.Key
	}

	return out
}

// Roots are the keys marked #root, in the order of the file: the genre
// families. Every key when the file marks none.
func (a *Reference) Roots() []string {
	out := []string{}
	for _, g := range a.List {
		if g.Root {
			out = append(out, g.Key)
		}
	}

	if len(out) == 0 {
		return a.Keys()
	}

	return out
}

// ID is the number of a key.
func (a *Reference) ID(key string) (int, bool) {
	id, ok := a.ids[key]
	return id, ok
}

// Text is the reference for the model: "key = Title" lines.
func (a *Reference) Text() string {
	var b strings.Builder
	for _, g := range a.List {
		b.WriteString(g.Key)
		b.WriteString(" = ")
		b.WriteString(g.Title)
		b.WriteByte('\n')
	}

	return strings.TrimSpace(b.String())
}

// RootsText is the list of the genre families for the model.
func (a *Reference) RootsText() string {
	return strings.Join(a.Roots(), ", ")
}

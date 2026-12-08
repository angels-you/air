package genres

import (
	"fmt"
	"strings"
	"testing"
)

func TestReferenceFile(t *testing.T) {
	a, err := Load("../../prompts/refgenres.txt")
	if err != nil {
		t.Fatal(err)
	}

	for key, id := range map[string]int{"pop": 1, "pop.synth": 2, "pop.dream": 3, "children": 3300, "holiday.halloween": 3404, "other": 10000} {
		got, ok := a.ID(key)
		if !ok || got != id {
			t.Errorf("%s = %d %v, want %d", key, got, ok, id)
		}
	}

	if _, ok := a.ID("synthpop"); ok {
		t.Error("a label that is not a key has a number")
	}

	keys := a.Keys()
	if len(keys) != len(a.List) || keys[0] != "pop" || len(a.SHA256) != 64 {
		t.Errorf("keys = %d, first %s", len(keys), keys[0])
	}

	// every subgenre has its parent
	for _, k := range keys {
		if i := strings.LastIndex(k, "."); i > 0 {
			if _, ok := a.ID(k[:i]); !ok {
				t.Errorf("%s has no parent", k)
			}
		}
	}

	// the genre families: top keys marked #root, without other
	roots := a.Roots()
	if len(roots) < 10 || roots[0] != "pop" || roots[1] != "rock" {
		t.Errorf("roots = %v", roots)
	}
	for _, k := range roots {
		if strings.Contains(k, ".") || k == "other" {
			t.Errorf("%s is not a genre family", k)
		}
	}
	if !strings.HasPrefix(a.RootsText(), "pop, rock, ") {
		t.Errorf("roots text = %.40s", a.RootsText())
	}

	text := a.Text()
	if !strings.HasPrefix(text, "pop = Pop\npop.synth = Synth Pop\n") || strings.Contains(text, "iota") || strings.Contains(text, "Madonna") {
		t.Errorf("text = %.80s", text)
	}
}

func TestParse(t *testing.T) {
	a, err := Parse([]byte("package genres\n\n// type=int16 name=Genre\n\n// ROCK\nrock   //iota=100 title{Rock} #root r1{1}\nrock.hard //title{Hard Rock}\n\nrock.soft\t//r1{100}\njazz //iota=1500 title{ Jazz }\n"))
	if err != nil {
		t.Fatal(err)
	}

	want := []Genre{{"rock", 100, "Rock", true}, {"rock.hard", 101, "Hard Rock", false}, {"rock.soft", 102, "rock.soft", false}, {"jazz", 1500, "Jazz", false}}
	if len(a.List) != len(want) {
		t.Fatalf("list = %+v", a.List)
	}
	for i, g := range want {
		if a.List[i] != g {
			t.Errorf("%d = %+v, want %+v", i, a.List[i], g)
		}
	}

	if r := a.Roots(); len(r) != 1 || r[0] != "rock" {
		t.Errorf("roots = %v", r)
	}

	// a file without #root: every key may be primary
	b, _ := Parse([]byte("rock //title{Rock}\nrock.hard //title{Hard Rock #root}\n"))
	if r := b.Roots(); len(r) != 2 {
		t.Errorf("roots without marks = %v", r)
	}
}

func TestParseErrors(t *testing.T) {
	many := ""
	for i := 0; i <= MaxGenres; i++ {
		many += fmt.Sprintf("g%d //title{G}\n", i)
	}

	for name, text := range map[string]string{
		"empty":      "package genres\n// nothing\n",
		"not a line": "pop //title{Pop}\nSynth Pop\n",
		"no comment": "pop\n",
		"twice":      "pop //title{Pop}\nrock //title{Rock}\npop //title{Pop}\n",
		"same id":    "pop //iota=5 title{Pop}\nrock //iota=5 title{Rock}\n",
		"id back":    "pop //iota=5 title{Pop}\npop.a //title{A}\nrock //iota=6 title{Rock}\n",
		"int16":      "pop //iota=32767 title{Pop}\nrock //title{Rock}\n",
		"zero":       "pop //iota=0 title{Pop}\n",
		"too many":   many,
		"too long":   strings.Repeat("a", MaxKeyBytes+1) + " //title{A}\n",
	} {
		_, err := Parse([]byte(text))
		if err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

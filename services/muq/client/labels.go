package client

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

// Dictionaries are the zero-shot label files of prompts/ and the names of
// their tag sets.
var Dictionaries = []string{"genres", "moods", "instruments", "vocals", "activities", "eras"}

// LoadLabels reads <name>.json of dir for every name. A file is
// {"version": "1", "labels": [{"label": "pop", "prompt": "pop music"}]}.
// missing lists the names without a readable file or without labels.
func LoadLabels(dir string, names ...string) (sets map[string][]Label, missing []string) {
	sets = map[string][]Label{}

	for _, name := range names {
		raw, err := os.ReadFile(filepath.Join(dir, name+".json"))
		if err != nil {
			missing = append(missing, name)
			continue
		}

		var doc struct {
			Labels []Label `json:"labels"`
		}
		err = json.Unmarshal(raw, &doc)
		if err != nil {
			missing = append(missing, name)
			continue
		}

		seen := map[string]bool{}
		var list []Label
		for _, l := range doc.Labels {
			l.Label, l.Prompt = strings.TrimSpace(l.Label), strings.TrimSpace(l.Prompt)
			if l.Label == "" || seen[l.Label] {
				continue
			}

			seen[l.Label] = true
			list = append(list, l)
		}

		if len(list) == 0 {
			missing = append(missing, name)
			continue
		}

		sets[name] = list
	}

	return sets, missing
}

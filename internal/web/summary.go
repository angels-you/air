package web

import (
	"github.com/angels-you/air/models"
)

// Summary is the headline of a report for the page and the history:
// measured values next to the summary genre, never merged.
type Summary struct {
	Status   models.Status `json:"status"`
	Kind     string        `json:"kind"`
	Genre    string        `json:"genre,omitempty"` // summary.genres.primary
	Moods    []string      `json:"moods,omitempty"` // the first summary moods
	BPM      *float64      `json:"bpm"`
	Key      string        `json:"key,omitempty"` // "A minor"
	LUFS     *float64      `json:"lufs"`          // integrated
	Duration *float64      `json:"duration"`      // seconds
	Short    string        `json:"short,omitempty"`
	Error    string        `json:"error,omitempty"` // the first job error of a failed report
	Cost     float64       `json:"cost"`            // USD, estimated
}

// Summarize is the headline of a report.
func Summarize(res *models.Result) Summary {
	s := Summary{Status: res.Status, Kind: res.Kind, Cost: res.Cost.Total}

	if t := res.Technical; t != nil {
		s.Duration = t.Duration
		if t.Loudness != nil {
			s.LUFS = t.Loudness.IntegratedLUFS
		}
	}

	if m := res.Music; m != nil {
		s.BPM = m.BPM
		if m.Key != nil {
			s.Key = *m.Key
			if m.Scale != nil {
				s.Key += " " + *m.Scale
			}
		}
	}

	if sum := res.Summary; sum != nil {
		s.Genre = sum.Genres.Primary
		s.Short = sum.Description.Short
		s.Moods = sum.Moods[:min(len(sum.Moods), 3)]
	}

	if res.Status == models.StatusFailed && len(res.Errors) > 0 && res.Errors[0] != nil {
		s.Error = res.Errors[0].Message
	}

	return s
}

package models

import "encoding/json"

// Recognitions accepts both new provider results and previously stored
// answers, reports and NATS messages with a single recognition object.
type Recognitions []*Recognition

// UnmarshalJSON flattens a legacy answer without repeating its first match.
func (a *Recognitions) UnmarshalJSON(data []byte) error {
	if len(data) == 0 || data[0] != '{' {
		return json.Unmarshal(data, (*[]*Recognition)(a))
	}

	var old struct {
		Recognition
		Matches []*Recognition `json:"matches"`
	}
	if err := json.Unmarshal(data, &old); err != nil {
		return err
	}
	if len(old.Matches) == 0 {
		old.Matches = []*Recognition{&old.Recognition}
	}
	*a = Recognitions{}
	for _, rec := range old.Matches {
		if rec != nil && rec.Matched {
			rec.Method = MethodAudioFingerprint
			*a = append(*a, rec)
		}
	}
	return nil
}

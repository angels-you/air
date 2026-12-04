package models

// Fingerprint identifies a recording; it is not a similarity embedding.
type Fingerprint struct {
	Provider    string   `json:"provider"`
	Algorithm   string   `json:"algorithm"`
	Version     string   `json:"version"`
	Duration    *float64 `json:"duration"` // seconds fingerprinted
	Fingerprint string   `json:"fingerprint"`
}

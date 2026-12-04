package models

// Cost of one provider call: always an estimate from config/pricing.json
// and the reported usage, never confirmed billing.
type Cost struct {
	Currency  string   `json:"currency"`
	Estimated bool     `json:"estimated"`
	Amount    float64  `json:"amount"`             // USD
	Reserved  *float64 `json:"reserved,omitempty"` // USD reserved before the call
	Basis     string   `json:"basis,omitempty"`    // usage, estimate, local
	PriceID   string   `json:"price_id,omitempty"` // the pricing.json entry
}

// CostReport is the cost block of the report.
type CostReport struct {
	Currency  string             `json:"currency"`
	Estimated bool               `json:"estimated"`
	Total     float64            `json:"total"`
	Budget    *float64           `json:"budget"`
	Providers map[string]float64 `json:"providers"`
}

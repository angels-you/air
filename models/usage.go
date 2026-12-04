package models

// Usage of one provider call or of a whole job.
type Usage struct {
	InputTokens      int64   `json:"input_tokens"`
	OutputTokens     int64   `json:"output_tokens"`
	AudioInputTokens int64   `json:"audio_input_tokens,omitempty"`
	CachedTokens     int64   `json:"cached_tokens,omitempty"`
	AudioSeconds     float64 `json:"audio_seconds"`
	Requests         int64   `json:"requests,omitempty"`
	CPUSeconds       float64 `json:"cpu_seconds"`
	GPUSeconds       float64 `json:"gpu_seconds"`
}

// Add sums b into a.
func (a *Usage) Add(b *Usage) {
	if b == nil {
		return
	}

	a.InputTokens += b.InputTokens
	a.OutputTokens += b.OutputTokens
	a.AudioInputTokens += b.AudioInputTokens
	a.CachedTokens += b.CachedTokens
	a.AudioSeconds += b.AudioSeconds
	a.Requests += b.Requests
	a.CPUSeconds += b.CPUSeconds
	a.GPUSeconds += b.GPUSeconds
}

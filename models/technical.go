package models

// Technical are the measured characteristics of the file (ffprobe,
// ffmpeg). They are never changed by an AI model.
type Technical struct {
	// Envelope is the transient linear amplitude from the existing R128 pass.
	Envelope []float64 `json:"-"`

	Duration      *float64 `json:"duration"`       // seconds
	Size          int64    `json:"size"`           // bytes
	SHA256        string   `json:"sha256"`         // of the original file
	Format        string   `json:"format"`         // container: flac, mp3, wav, m4a, ...
	Codec         string   `json:"codec"`          // first audio stream
	Bitrate       *int64   `json:"bitrate"`        // bits per second
	SampleRate    *int     `json:"sample_rate"`    // Hz
	BitDepth      *int     `json:"bit_depth"`      // bits per sample, null for lossy codecs
	Channels      *int     `json:"channels"`       //
	ChannelLayout string   `json:"channel_layout"` // stereo, mono, 5.1, ...
	Lossless      *bool    `json:"lossless"`       //

	Loudness *Loudness `json:"loudness"`
	Quality  *Quality  `json:"quality"`
	Silence  *Silence  `json:"silence"`
	Dynamics *Dynamics `json:"dynamics"`

	Artwork  *Artwork          `json:"artwork"`
	Metadata map[string]string `json:"metadata"` // embedded tags, lower case keys

	Source string `json:"source,omitempty"` // ffmpeg, or bee when reused
}

// Loudness are EBU R128 measurements of the decoded signal without any
// normalization.
type Loudness struct {
	IntegratedLUFS     *float64 `json:"integrated_lufs"`      // LUFS
	LRA                *float64 `json:"lra"`                  // LU
	ShortTermMaxLUFS   *float64 `json:"short_term_max_lufs"`  // LUFS, 3 s window
	MomentaryMaxLUFS   *float64 `json:"momentary_max_lufs"`   // LUFS, 400 ms window
	TruePeakDBTP       *float64 `json:"true_peak_dbtp"`       // dBTP
	SamplePeakDBFS     *float64 `json:"sample_peak_dbfs"`     // dBFS
	RMSDBFS            *float64 `json:"rms_dbfs"`             // dBFS, all channels
	IntegratedThresold *float64 `json:"integrated_threshold"` // LUFS, the gating threshold
}

// Quality are signal defects.
type Quality struct {
	Clipping          *bool    `json:"clipping"`
	ClippedSamples    *int64   `json:"clipped_samples"`    // samples at full scale
	DCOffset          *float64 `json:"dc_offset"`          // linear, -1..1
	StereoCorrelation *float64 `json:"stereo_correlation"` // -1..1, null for mono
	NoiseFloorDBFS    *float64 `json:"noise_floor_dbfs"`   // dBFS
}

// Silence at the edges and in total.
type Silence struct {
	Start       *float64 `json:"start"`        // seconds of silence at the start
	End         *float64 `json:"end"`          // seconds of silence at the end
	Total       *float64 `json:"total"`        // seconds of silence in total
	ThresholdDB float64  `json:"threshold_db"` // dBFS used
	MinDuration float64  `json:"min_duration"` // seconds, shortest silence counted
}

// Dynamics derived from the measurements.
type Dynamics struct {
	CrestFactorDB *float64 `json:"crest_factor_db"` // sample peak minus RMS, dB
	PLRDB         *float64 `json:"plr_db"`          // true peak minus integrated loudness, dB
}

// Artwork is the embedded cover, its metadata only.
type Artwork struct {
	Present bool   `json:"present"`
	Codec   string `json:"codec,omitempty"`
	Width   *int   `json:"width"`  // pixels
	Height  *int   `json:"height"` // pixels
}

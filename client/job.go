package client

import (
	"time"

	"github.com/nats-io/nuid"

	"github.com/angels-you/air/models"
)

// NewJob is a job for the track id (an integer or a string) and its audio
// url, with a new job_id, the current time and the default options
// (everything asked for). The id comes back in every part of the report
// and in Progress.ID. Always start from it or from
// models.DefaultOptions: the zero models.Options turns every block of the
// report off.
func NewJob(id any, url string) *models.Job {
	return &models.Job{
		JobID:   nuid.Next(),
		ID:      id,
		URL:     url,
		Created: time.Now().Unix(),
		Options: models.DefaultOptions(),
	}
}

// NewStructureJob requests only the built-in analysis of Bee waveform peaks.
// Duration is in seconds. Both the NATS and gRPC clients accept this job.
func NewStructureJob(id any, duration float64, waveform []byte) *models.Job {
	j := NewJob(id, "")
	j.Options = models.Options{Profile: "custom", Providers: []string{models.StructureMath}, Structure: true}
	j.Technical = &models.Technical{Duration: &duration}
	j.Waveform = waveform
	return j
}

// Package client talks to the songformer service (services/songformer):
// the sections of a track with the SongFormer model. The service speaks
// the common structure interface of AIR, so this is its client with the
// labels of the model.
package client

import "github.com/angels-you/air/services/structure"

// Provider is the name of the service in its answers.
const Provider = "songformer"

// Labels are the sections the released checkpoint can name; the service
// answers "inst" and "pre-chorus" of the model as instrumental and pre.
var Labels = []string{
	structure.Intro, structure.Verse, structure.Chorus, structure.Bridge,
	structure.Instrumental, structure.Outro, structure.Silence, structure.Pre,
}

// Result, Segment, Health and Error are those of the common interface.
type (
	Result  = structure.Result
	Segment = structure.Segment
	Health  = structure.Health
	Error   = structure.Error
)

// Client of one songformer service: Structure, Recognize, Health, Ready.
type Client = structure.Client

// New client. A track takes seconds on a GPU and about its own length on a CPU.
func New(baseURL string) *Client {
	return structure.New(baseURL)
}

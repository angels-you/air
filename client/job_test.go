package client_test

import (
	"reflect"
	"testing"

	"github.com/angels-you/air/client"
	"github.com/angels-you/air/models"
)

// TestNewJob checks that a new job has its own id, the time and the default options.
func TestNewJob(t *testing.T) {
	a := client.NewJob(12345, "https://storage.example.com/song.flac")
	b := client.NewJob("track-9", "https://storage.example.com/b.flac")

	if a.JobID == "" || a.JobID == b.JobID {
		t.Fatalf("job ids are not unique: %q %q", a.JobID, b.JobID)
	}
	if a.ID != 12345 || b.ID != "track-9" {
		t.Fatalf("track ids changed: %v %v", a.ID, b.ID)
	}
	if a.URL != "https://storage.example.com/song.flac" || a.Created == 0 {
		t.Fatalf("url or created not set: %+v", a)
	}
	if !reflect.DeepEqual(a.Options, models.DefaultOptions()) {
		t.Fatalf("options are not the defaults: %+v", a.Options)
	}
}

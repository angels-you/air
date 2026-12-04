// Command basicpitch sends an audio file to the Basic Pitch service and
// prints the answer; -midi and -notes write the files instead of
// printing them inline.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"

	basicpitch "github.com/angels-you/air/services/basicpitch/client"
)

// main runs the tool.
func main() {
	base := flag.String("url", "http://127.0.0.1:18111", "Basic Pitch service URL")
	file := flag.String("file", "", "Audio file")
	midi := flag.String("midi", "", "Write the MIDI file here")
	notes := flag.String("notes", "", "Write the note list (JSON) here")
	bends := flag.Bool("bends", false, "Pitch bends of every note in the note list")
	onset := flag.Float64("onset", 0, "Onset threshold (default of the model: 0.5)")
	frame := flag.Float64("frame", 0, "Frame threshold (default of the model: 0.3)")
	minNote := flag.Float64("min-note-ms", 0, "Minimum note length in ms (default of the model: 127.7)")
	ready := flag.Bool("ready", false, "Only check readiness and print the model")
	flag.Parse()

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()

	c := basicpitch.New(*base)
	c.APIKey = os.Getenv("BASICPITCH_API_KEY")

	var out any
	if *ready {
		if err := c.Ready(ctx); err != nil {
			fail(err)
		}

		m, err := c.Model(ctx)
		if err != nil {
			fail(err)
		}
		out = m
	} else {
		if *file == "" {
			flag.Usage()
			os.Exit(2)
		}

		r, err := c.TranscribeFile(ctx, *file, basicpitch.Options{
			OnsetThreshold: *onset, FrameThreshold: *frame, MinimumNoteMS: *minNote,
			Bends: *bends, NoMIDI: *midi == "", NoNotes: *notes == "",
		})
		if err != nil {
			fail(err)
		}

		// the large parts go to files, the rest is printed
		if *midi != "" && len(r.MIDI) > 0 {
			if err := os.WriteFile(*midi, r.MIDI, 0o600); err != nil {
				fail(err)
			}
		}
		if *notes != "" {
			b, err := json.Marshal(r.Notes)
			if err != nil {
				fail(err)
			}
			if err := os.WriteFile(*notes, b, 0o600); err != nil {
				fail(err)
			}
		}
		r.MIDI, r.Notes = nil, nil
		out = r
	}

	e := json.NewEncoder(os.Stdout)
	e.SetIndent("", "  ")
	if err := e.Encode(out); err != nil {
		fail(err)
	}
}

// fail prints the error and exits.
func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}

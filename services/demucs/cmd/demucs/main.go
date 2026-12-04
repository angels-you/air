// Command demucs sends one audio file to the demucs service, unpacks the
// stems into a folder and prints the manifest.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"time"

	demucs "github.com/angels-you/air/services/demucs/client"
)

func main() {
	base := flag.String("url", "http://127.0.0.1:8080", "service url")
	input := flag.String("in", "", "input audio file")
	output := flag.String("out", "stems", "folder of the stems")
	format := flag.String("format", "wav", "wav or flac")
	bits := flag.Int("bits", 16, "16 or 24")
	shifts := flag.Int("shifts", -1, "random shifts 0..5, -1: the service default")
	overlap := flag.Float64("overlap", -1, "segment overlap 0..0.75, -1: the service default")
	segment := flag.Int("segment", 0, "model segment in seconds, 0: the model default")
	ready := flag.Bool("ready", false, "only ask /readyz")
	timeout := flag.Duration("timeout", 30*time.Minute, "request timeout")
	flag.Parse()

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()

	ctx, cancel = context.WithTimeout(ctx, *timeout)
	defer cancel()

	c := demucs.New(*base)
	c.Token = os.Getenv("DEMUCS_API_KEY")

	if *ready {
		info, err := c.Ready(ctx)
		if err != nil {
			fail(err)
		}

		show(info)
		return
	}

	if *input == "" {
		flag.Usage()
		os.Exit(2)
	}

	opts := demucs.Options{Format: *format, Bits: *bits, Segment: *segment}
	if *shifts >= 0 {
		opts.Shifts = shifts
	}
	if *overlap >= 0 {
		opts.Overlap = overlap
	}

	res, err := c.Separate(ctx, *input, *output, opts)
	if err != nil {
		fail(err)
	}

	show(res)
}

// show writes v as indented json.
func show(v any) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fail(err)
	}
}

// fail ends with the error.
func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}

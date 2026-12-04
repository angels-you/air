// Command clap sends one audio file to the CLAP service and prints the
// answer: go run ./services/clap/cmd/clap -prompts prompts song.wav
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"time"

	clap "github.com/angels-you/air/services/clap/client"
)

// names of the zero-shot dictionaries of prompts/
var names = []string{"genres", "moods", "instruments", "vocals", "activities", "eras"}

// main runs one analysis.
func main() {
	endpoint := flag.String("url", env("CLAP_URL", "http://127.0.0.1:8080"), "service url")
	prompts := flag.String("prompts", "prompts", "folder of the zero-shot dictionaries, empty: no tags")
	seconds := flag.Float64("seconds", 10, "window length")
	overlap := flag.Float64("overlap", 2, "window overlap")
	segments := flag.Bool("segments", false, "return the vector of every window")
	top := flag.Int("top", 10, "labels per dictionary")
	out := flag.String("o", "", "write the full JSON answer to this file")
	timeout := flag.Duration("timeout", 10*time.Minute, "request timeout")
	flag.Parse()

	if flag.NArg() != 1 {
		log.Fatal("usage: clap [flags] /path/audio")
	}

	c, err := clap.New(*endpoint, os.Getenv("CLAP_API_KEY"), nil)
	if err != nil {
		log.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	err = c.Health(ctx)
	if err != nil {
		log.Fatal(err)
	}

	o := clap.Options{SegmentSeconds: *seconds, SegmentOverlap: overlap, IncludeSegments: *segments, Top: *top}
	if *prompts != "" {
		var missing []string
		o.Dictionaries, missing = clap.LoadDictionaries(*prompts, names...)
		if len(missing) > 0 {
			log.Printf("dictionaries not found in %s: %v", *prompts, missing)
		}
	}

	started := time.Now()
	r, err := c.AnalyzeFile(ctx, flag.Arg(0), o)
	if err != nil {
		log.Fatal(err)
	}

	if *out != "" {
		body, err := json.MarshalIndent(r, "", " ")
		if err != nil {
			log.Fatal(err)
		}

		err = os.WriteFile(*out, body, 0o600)
		if err != nil {
			log.Fatal(err)
		}
	}

	fmt.Printf("%s@%s %d dimensions, %.1fs audio, %d windows, service %dms, total %dms\n",
		r.Model, r.Revision[:min(8, len(r.Revision))], r.Dimensions, r.DurationSeconds, r.SegmentsUsed, r.ElapsedMS, time.Since(started).Milliseconds())

	if r.Cohesion != nil {
		fmt.Printf("cohesion     mean %.3f min %.3f\n", r.Cohesion.Mean, r.Cohesion.Min)
	}

	for _, w := range r.Warnings {
		fmt.Println("warning:", w)
	}

	for _, name := range names {
		tags := r.Tags[name]
		if len(tags) == 0 {
			continue
		}

		fmt.Printf("%-12s", name)
		for _, t := range tags[:min(5, len(tags))] {
			fmt.Printf(" %s %.3f (%.0f%%)", t.Label, t.Score, t.Support*100)
		}
		fmt.Println()
	}
}

// env reads a variable with a default.
func env(key, def string) string {
	v := os.Getenv(key)
	if v == "" {
		return def
	}

	return v
}

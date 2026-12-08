// Command condense sends one audio file to the condense service and prints
// the cut list: go run ./services/condense/cmd/condense song.wav
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"time"

	"github.com/angels-you/air/services/condense/client"
)

// main runs the tool.
func main() {
	defaultURL := os.Getenv("CONDENSE_URL")
	if defaultURL == "" {
		defaultURL = "http://localhost:20012"
	}

	url := flag.String("url", defaultURL, "condense service url")
	block := flag.Float64("block", 0, "length of the compared sequences, 5 to 15 seconds; 0: the default of the service")
	threshold := flag.Float64("threshold", 0, "similarity from which two sequences are a repeat, 0 to 1; 0: the default of the service")
	minKeep := flag.Float64("min-keep", 0, "the kept parts are never shorter than this in total, seconds; 0: the default of the service")
	asJSON := flag.Bool("json", false, "print the answer as JSON instead of a table")
	timeout := flag.Duration("timeout", 10*time.Minute, "request timeout")
	flag.Parse()

	if flag.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: condense [-url URL] [-block S] [-threshold T] [-min-keep S] [-json] audio.wav")
		os.Exit(2)
	}

	root, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	ctx, cancel := context.WithTimeout(root, *timeout)
	defer cancel()

	c := client.New(*url)
	c.APIKey = os.Getenv("CONDENSE_API_KEY")
	c.HTTP.Timeout = *timeout

	if _, err := c.Ready(ctx); err != nil {
		log.Fatal(err)
	}

	r, err := c.CondenseFile(ctx, flag.Arg(0), client.Options{BlockSeconds: *block, Threshold: *threshold, MinKeepSeconds: *minKeep})
	if err != nil {
		log.Fatal(err)
	}

	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(r); err != nil {
			log.Fatal(err)
		}

		return
	}

	table(r)
}

// table prints the cut list for reading.
func table(r *client.Result) {
	tempo := "no beat"
	if r.Tempo != nil {
		tempo = fmt.Sprintf("%.1f bpm", *r.Tempo)
	}

	fmt.Printf("%s %s: %s -> %s (ratio %.2f), %d segments, %d groups, %s, blocks of %.1f s, threshold %.2f, %d ms\n",
		r.Engine, r.Version, clock(r.Duration), clock(r.CondensedSeconds), r.Ratio, len(r.Segments), len(r.Groups), tempo, r.BlockSeconds, r.Threshold, r.ElapsedMS)

	fmt.Println("\nkept     start      end   seconds  rank  group  repeats  covers")
	for _, s := range r.Segments {
		fmt.Printf("      %7s  %7s  %8.1f  %4d  %5d  %7d  %6.1f\n", clock(s.Start), clock(s.End), s.End-s.Start, s.Rank, s.Group, s.Repeats, s.Covers)
	}

	fmt.Println("\ngroup  repeats  seconds  similarity  occurrences")
	for _, g := range r.Groups {
		fmt.Printf("%5d  %7d  %7.1f  %10.2f ", g.ID, g.Repeats, g.Seconds, g.Similarity)
		for _, m := range g.Members {
			fmt.Printf(" %s-%s", clock(m.Start), clock(m.End))
		}
		fmt.Println()
	}

	for _, w := range r.Warnings {
		fmt.Println("warning:", w)
	}
}

// clock is seconds as m:ss.s.
func clock(seconds float64) string {
	m := int(seconds) / 60
	return fmt.Sprintf("%d:%04.1f", m, seconds-float64(m*60))
}

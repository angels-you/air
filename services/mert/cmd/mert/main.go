// Command mert sends audio files to the MERT service and prints the
// answer; with two files and -cosine it prints their cosine similarity.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	mert "github.com/angels-you/air/services/mert/client"
)

// main parses the flags and runs the request.
func main() {
	base := flag.String("url", "http://localhost:8080", "service url")
	layer := flag.String("layer", "", "mean (default), last or a hidden state index")
	window := flag.Float64("window", 0, "window seconds (service default 5)")
	segments := flag.Bool("segments", false, "return the segment vectors")
	segment := flag.Float64("segment", 0, "segment seconds (service default 30)")
	raw := flag.Bool("raw", false, "do not L2 normalize")
	info := flag.Bool("info", false, "print the service info and exit")
	cosine := flag.Bool("cosine", false, "with two files: print their cosine similarity")
	timeout := flag.Duration("timeout", 15*time.Minute, "request timeout")
	flag.Parse()

	err := run(*base, *info, *cosine, *timeout, mert.Options{Layer: *layer, WindowSeconds: *window, Segments: *segments, SegmentSeconds: *segment, Raw: *raw})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// run talks to the service.
func run(base string, info, cosine bool, timeout time.Duration, o mert.Options) error {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	c, err := mert.New(base, os.Getenv("MERT_API_KEY"), nil)
	if err != nil {
		return err
	}

	out := json.NewEncoder(os.Stdout)

	if info {
		err = c.Ready(ctx)
		if err != nil {
			return err
		}

		v, err := c.Info(ctx)
		if err != nil {
			return err
		}

		return out.Encode(v)
	}

	if cosine {
		if flag.NArg() != 2 {
			return fmt.Errorf("usage: mert -cosine a.wav b.wav")
		}

		a, err := c.EmbedFile(ctx, flag.Arg(0), o)
		if err != nil {
			return err
		}

		b, err := c.EmbedFile(ctx, flag.Arg(1), o)
		if err != nil {
			return err
		}

		v, err := mert.Cosine(a.Embedding, b.Embedding)
		if err != nil {
			return err
		}

		return out.Encode(map[string]any{"score_type": mert.ScoreCosine, "cosine": v})
	}

	if flag.NArg() != 1 {
		return fmt.Errorf("usage: mert [flags] audio.wav")
	}

	r, err := c.EmbedFile(ctx, flag.Arg(0), o)
	if err != nil {
		return err
	}

	return out.Encode(r)
}

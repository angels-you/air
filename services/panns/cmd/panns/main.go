package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"

	"github.com/angels-you/air/services/panns/client"
)

func main() {
	base := flag.String("url", "http://127.0.0.1:8096", "PANNs service URL")
	file := flag.String("file", "", "Audio file")
	top := flag.Int("top", 20, "Number of tags")
	segments := flag.Bool("segments", false, "Return segment tags")
	segtop := flag.Int("segment-top", 5, "Number of tags per segment")
	no := flag.Bool("no-embedding", false, "Omit embedding")
	flag.Parse()
	if *file == "" {
		flag.Usage()
		os.Exit(2)
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	c := panns.New(*base)
	c.APIKey = os.Getenv("PANNS_API_KEY")
	r, err := c.AnalyzeFile(ctx, *file, panns.Options{TopK: *top, Segments: *segments, SegmentTopK: *segtop, NoEmbedding: *no})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	e := json.NewEncoder(os.Stdout)
	e.SetIndent("", "  ")
	if err = e.Encode(r); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

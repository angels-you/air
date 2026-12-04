// Command musicnn sends one audio file to the musicnn service and prints
// the answer as JSON.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	musicnn "github.com/angels-you/air/services/musicnn/client"
)

// main parses the flags and calls the service.
func main() {
	base := os.Getenv("MUSICNN_URL")
	if base == "" {
		base = musicnn.DefaultURL
	}

	endpoint := flag.String("url", base, "service url")
	model := flag.String("models", "", "comma separated models, empty: all the service loaded")
	noEmbeddings := flag.Bool("no-embeddings", false, "leave the embeddings out")
	taggram := flag.Bool("taggram", false, "include the tag scores of every window")
	health := flag.Bool("health", false, "ask the readiness route and exit")
	timeout := flag.Duration("timeout", 10*time.Minute, "request timeout")
	flag.Parse()

	c := musicnn.New(*endpoint)
	c.Token = os.Getenv("MUSICNN_TOKEN")

	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	if *health {
		h, err := c.Health(ctx)
		if err != nil {
			fail(err)
		}

		show(h)
		return
	}

	if flag.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: musicnn [options] file")
		os.Exit(2)
	}

	opts := musicnn.Options{NoEmbeddings: *noEmbeddings, Taggram: *taggram}
	if *model != "" {
		opts.Models = strings.Split(*model, ",")
	}

	result, err := c.AnalyzeFile(ctx, flag.Arg(0), opts)
	if err != nil {
		fail(err)
	}

	show(result)
}

// show writes v as indented JSON.
func show(v any) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	err := enc.Encode(v)
	if err != nil {
		fail(err)
	}
}

// fail prints the error and exits.
func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}

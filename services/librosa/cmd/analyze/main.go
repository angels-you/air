// Command analyze sends one audio file to the librosa service and prints the answer.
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

	"github.com/angels-you/air/services/librosa/client"
)

// main runs the tool.
func main() {
	defaultURL := os.Getenv("LIBROSA_URL")
	if defaultURL == "" {
		defaultURL = "http://localhost:8091"
	}

	url := flag.String("url", defaultURL, "librosa service url")
	timeout := flag.Duration("timeout", 10*time.Minute, "request timeout")
	flag.Parse()

	if flag.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: analyze [-url URL] audio.wav")
		os.Exit(2)
	}

	root, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	ctx, cancel := context.WithTimeout(root, *timeout)
	defer cancel()

	c := client.New(*url)
	c.APIKey = os.Getenv("LIBROSA_API_KEY")
	c.HTTP.Timeout = *timeout

	if _, err := c.Ready(ctx); err != nil {
		log.Fatal(err)
	}

	r, err := c.AnalyzeFile(ctx, flag.Arg(0))
	if err != nil {
		log.Fatal(err)
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		log.Fatal(err)
	}
}

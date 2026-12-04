// SPDX-License-Identifier: MIT

// Command essentia calls a running essentia service: without -file it
// prints the readiness, with -file the analysis of that audio file.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/angels-you/air/services/essentia/client"
)

// main prints the json answer of the service.
func main() {
	base := flag.String("url", "http://127.0.0.1:8091", "service URL")
	file := flag.String("file", "", "audio file")
	timeout := flag.Duration("timeout", 10*time.Minute, "request timeout")
	flag.Parse()

	c, err := client.New(*base, os.Getenv("API_TOKEN"))
	if err != nil {
		fail(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	var result any
	if *file == "" {
		result, err = c.Ready(ctx)
	} else {
		result, err = c.AnalyzeFile(ctx, *file)
	}
	if err != nil {
		fail(err)
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	err = enc.Encode(result)
	if err != nil {
		fail(err)
	}
}

// fail prints the error and exits.
func fail(err error) { fmt.Fprintln(os.Stderr, err); os.Exit(1) }

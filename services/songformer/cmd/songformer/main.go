// songformer calls the songformer service from the command line.
//
//	songformer -op ready
//	songformer -file track.mp3
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/angels-you/air/services/songformer/client"
)

// main runs one operation and prints the json answer.
func main() {
	url := flag.String("url", "http://127.0.0.1:20011", "service url")
	op := flag.String("op", "structure", "structure or ready")
	file := flag.String("file", "", "audio file (structure)")
	timeout := flag.Duration("timeout", 30*time.Minute, "request timeout")
	flag.Parse()

	c := client.New(*url)
	c.APIKey = os.Getenv("SONGFORMER_API_KEY")

	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	var out any
	var err error

	switch *op {
	case "ready":
		out, err = c.Ready(ctx)
	case "structure":
		if *file == "" {
			err = fmt.Errorf("-file is required")
			break
		}
		out, err = c.Structure(ctx, *file)
	default:
		err = fmt.Errorf("unknown operation %s", *op)
	}

	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	enc.Encode(out)
}

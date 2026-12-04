// muqctl calls the muq service from the command line.
//
//	muqctl -op ready
//	muqctl -file track.wav [-prompts ../../prompts] [-segments] [-top 10]
//	muqctl -op text -texts "dream pop,sad piano music"
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/angels-you/air/services/muq/client"
)

// main runs one operation and prints the json answer.
func main() {
	url := flag.String("url", "http://127.0.0.1:8090", "service url")
	op := flag.String("op", "analyze", "analyze, text or ready")
	file := flag.String("file", "", "audio file (analyze)")
	prompts := flag.String("prompts", "", "folder of the label dictionaries (genres.json, ...): zero-shot tags")
	segments := flag.Bool("segments", false, "return the vector of every window")
	top := flag.Int("top", -1, "labels per set, 0 all, -1 service default")
	texts := flag.String("texts", "", "comma separated texts (text)")
	timeout := flag.Duration("timeout", 30*time.Minute, "request timeout")
	flag.Parse()

	c := client.New(*url, os.Getenv("MUQ_API_KEY"))
	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	var out any
	var err error

	switch *op {
	case "ready":
		out, err = c.Ready(ctx)
	case "analyze":
		o := client.Options{Segments: *segments}
		if *prompts != "" {
			var missing []string
			o.Labels, missing = client.LoadLabels(*prompts, client.Dictionaries...)
			for _, name := range missing {
				fmt.Fprintln(os.Stderr, "no dictionary", name+".json in", *prompts)
			}
		}
		if *top >= 0 {
			o.TopK = top
		}
		out, err = c.AnalyzeFile(ctx, *file, o)
	case "text":
		out, err = c.Text(ctx, strings.Split(*texts, ","))
	default:
		err = fmt.Errorf("unknown operation %s", *op)
	}

	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	err = enc.Encode(out)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

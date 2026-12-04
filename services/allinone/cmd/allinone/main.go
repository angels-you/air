// Command allinone sends one audio file to the allinone service and
// prints the answer as json.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"

	"github.com/angels-you/air/services/allinone/client"
)

func main() {
	url := flag.String("url", "http://localhost:8090", "service url")
	ready := flag.Bool("ready", false, "only ask whether the model is loaded")
	stems := flag.Bool("stems", false, "the argument is a folder with bass.wav, drums.wav, other.wav and vocals.wav of htdemucs")
	flag.Parse()

	if !*ready && flag.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: allinone [-url URL] track.wav | allinone [-url URL] -stems folder | allinone [-url URL] -ready")
		os.Exit(2)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	c := client.New(*url)
	c.APIKey = os.Getenv("ALLINONE_API_KEY")

	var out any
	var err error
	switch {
	case *ready:
		out, err = c.Ready(ctx)
	case *stems:
		dir := flag.Arg(0)
		out, err = c.AnalyzeStems(ctx, client.Stems{
			Bass: filepath.Join(dir, "bass.wav"), Drums: filepath.Join(dir, "drums.wav"),
			Other: filepath.Join(dir, "other.wav"), Vocals: filepath.Join(dir, "vocals.wav"),
		})
	default:
		out, err = c.AnalyzeFile(ctx, flag.Arg(0))
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	enc := json.NewEncoder(os.Stdout)
	if err = enc.Encode(out); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

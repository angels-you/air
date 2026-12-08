// Command whisper sends one audio file to the whisper service and prints
// the json answer.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"time"

	whisper "github.com/angels-you/air/services/whisper/client"
)

// main parses the flags and calls the service.
func main() {
	base := flag.String("url", "http://localhost:8080", "service URL")
	file := flag.String("file", "", "audio file")
	language := flag.String("language", "", "language code (empty: detect)")
	task := flag.String("task", "", "transcribe (default) or translate")
	beam := flag.Int("beam", 0, "beam size (0: the default of the service)")
	noWords := flag.Bool("no-words", false, "skip word timestamps")
	vad := flag.String("vad", "", "voice activity filter: on, off (empty: the default of the service)")
	noGuard := flag.Bool("no-guard", false, "keep the segments the hallucination guards drop")
	detect := flag.Bool("detect", false, "only detect the language of the vocals, no transcription")
	windows := flag.Int("windows", 0, "with -detect: 30 s windows to listen to (0: the default of the service)")
	ready := flag.Bool("ready", false, "only print the readiness answer")
	timeout := flag.Duration("timeout", 15*time.Minute, "request timeout")
	flag.Parse()

	root, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	ctx, cancel := context.WithTimeout(root, *timeout)
	defer cancel()

	c := whisper.New(*base)
	c.APIKey = os.Getenv("WHISPER_API_KEY")
	c.HTTP.Timeout = *timeout

	var filter *bool
	switch *vad {
	case "on", "off":
		on := *vad == "on"
		filter = &on
	case "":
	default:
		flag.Usage()
		os.Exit(2)
	}

	var result any
	var err error
	switch {
	case *ready:
		result, err = c.Ready(ctx)
	case *file == "":
		flag.Usage()
		os.Exit(2)
	case *detect:
		result, err = c.LanguageFile(ctx, *file, *windows)
	default:
		result, err = c.TranscribeFile(ctx, *file, whisper.Options{
			Task: *task, Language: *language, BeamSize: *beam,
			NoWords: *noWords, VAD: filter, NoGuard: *noGuard,
		})
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	if err = enc.Encode(result); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

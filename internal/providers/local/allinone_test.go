package local

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/models/section"
	allinone "github.com/angels-you/air/services/allinone/client"
	"github.com/angels-you/air/services/structure"
)

// allInOneAnswer is a real answer of the service (harmonix-all on CPU,
// track non-ai-russian-female-vocal): every section, the beats of the
// first 30 seconds.
const allInOneAnswer = `{"model":"harmonix-all","version":"3.1.0","separator":"htdemucs","device":"cpu","duration":338.36,"processing_ms":264782,"bpm":83,
"beats":[0.74,1.49,2.21,2.93,3.64,4.38,5.1,5.81,6.53,7.27,7.99,8.71,9.42,10.16,10.88,11.6,12.32,13.05,13.77,14.49,15.21,15.94,16.66,17.38,18.1,18.83,19.55,20.27,20.99,21.72,22.44,23.17,23.88,24.61,25.33,26.05,26.77,27.5,28.22,28.94,29.66],
"downbeats":[0.74,3.64,6.53,9.42,12.32,15.21,18.1,20.99,23.88,26.77,29.66],
"beat_positions":[1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1],
"beat_strength":0.523,"downbeat_strength":0.5188,
"segments":[{"start":0,"end":0.02,"label":"start","confidence":0.7172,"boundary":null},
{"start":0.02,"end":23.87,"label":"intro","confidence":0.97,"boundary":0.2713},
{"start":23.87,"end":47.01,"label":"intro","confidence":0.6895,"boundary":0.1883},
{"start":47.01,"end":64.35,"label":"verse","confidence":0.9607,"boundary":0.285},
{"start":64.35,"end":87.49,"label":"chorus","confidence":0.5308,"boundary":0.1785},
{"start":87.49,"end":115.68,"label":"verse","confidence":0.9236,"boundary":0.1557},
{"start":115.68,"end":142.43,"label":"chorus","confidence":0.9074,"boundary":0.3554},
{"start":142.43,"end":168.45,"label":"verse","confidence":0.9172,"boundary":0.2281},
{"start":168.45,"end":196.64,"label":"verse","confidence":0.875,"boundary":0.1538},
{"start":196.64,"end":220.5,"label":"chorus","confidence":0.8788,"boundary":0.33},
{"start":220.5,"end":242.91,"label":"bridge","confidence":0.3367,"boundary":0.3535},
{"start":242.91,"end":266.05,"label":"chorus","confidence":0.5452,"boundary":0.2415},
{"start":266.05,"end":289.9,"label":"chorus","confidence":0.8927,"boundary":0.2441},
{"start":289.9,"end":310.14,"label":"chorus","confidence":0.8802,"boundary":0.0474},
{"start":310.14,"end":338.36,"label":"outro","confidence":0.6461,"boundary":0.2439}]}`

// allInOneResult decodes an answer like the client does.
func allInOneResult(t *testing.T, body string) *allinone.Result {
	t.Helper()

	var r allinone.Result
	if err := json.Unmarshal([]byte(body), &r); err != nil {
		t.Fatal(err)
	}

	return &r
}

// TestAllInOneOutput maps the real answer.
func TestAllInOneOutput(t *testing.T) {
	out := allInOneOutput(allInOneResult(t, allInOneAnswer))

	if out.Model != "harmonix-all" || out.Version != "3.1.0" || out.ElapsedMS != 264782 || out.Partial || len(out.Warnings) != 0 {
		t.Fatalf("%+v", out)
	}
	if out.AudioSeconds == nil || *out.AudioSeconds != 338.36 {
		t.Fatalf("audio seconds: %v", out.AudioSeconds)
	}

	f := out.Features
	want := map[string]any{
		"bpm": 83.0, "bpm_median": 83.33, "beat_interval_ms": 720.0, "beat_interval_std_ms": 8.94,
		"beats_count": 41, "downbeats_count": 11, "bars_count": 10,
		"beats_per_bar": 4, "time_signature": "4/4", "time_signature_share": 1.0,
		"beat_strength": 0.523, "downbeat_strength": 0.5188,
		"sections_count": 14, "chorus_count": 4, "verse_count": 3, "first_chorus_start": 64.35,
	}
	for k, v := range want {
		if !reflect.DeepEqual(f[k], v) {
			t.Errorf("feature %s = %v (%T), want %v", k, f[k], f[k], v)
		}
	}

	shares, _ := f["section_shares"].(map[string]any)
	if shares["chorus"] != 0.417 || shares["verse"] != 0.295 || shares["intro"] != 0.139 || shares["silence"] != nil {
		t.Errorf("shares: %v", shares)
	}

	var sum float64
	for _, v := range shares {
		sum += v.(float64)
	}
	if sum < 0.995 || sum > 1.005 {
		t.Errorf("shares sum to %v", sum)
	}

	counts, _ := f["section_counts"].(map[string]any)
	if counts["chorus"] != 6 || counts["verse"] != 4 || counts["bridge"] != 1 {
		t.Errorf("counts: %v", counts)
	}

	// what parse reads
	r := &models.ProviderResult{}
	parse(r, out, "allinone", "sha", 0)

	if len(r.Out.Beats) != 41 || r.Out.Beats[0] != 0.74 || len(r.Out.Downbeats) != 11 || r.Out.Downbeats[1] != 3.64 {
		t.Fatalf("beats: %v %v", r.Out.Beats, r.Out.Downbeats)
	}

	// the 20 ms "start" sliver went into the intro
	if len(r.Out.Structure) != 14 {
		t.Fatalf("structure: %+v", r.Out.Structure)
	}

	first, last := r.Out.Structure[0], r.Out.Structure[13]
	if first.Label != "intro" || first.Start != 0 || first.End != 23.87 || first.Confidence == nil || *first.Confidence != 0.97 {
		t.Errorf("first: %+v", first)
	}
	if last.Label != "outro" || last.End != 338.36 {
		t.Errorf("last: %+v", last)
	}

	sections, _ := out.Data["sections"].([]any)
	one, _ := sections[0].(map[string]any)
	if len(sections) != 14 || one["bars"] != 8 || one["boundary"] != nil || one["duration"] != 23.87 {
		t.Errorf("sections: %v", one)
	}

	seq, _ := out.Data["section_sequence"].([]string)
	if strings.Join(seq, " ") != "intro intro verse chorus verse chorus verse verse chorus bridge chorus chorus chorus outro" {
		t.Errorf("sequence: %v", seq)
	}
	if out.Data["section_confidence_type"] != "mean_softmax_probability" || out.Data["separator"] != "htdemucs" {
		t.Errorf("data: %v", out.Data)
	}

	// the frame arrays stay out of the published data
	kept := dropLarge(out.Data)
	if kept["beats"] != nil || kept["structure"] != nil || kept["sections"] == nil {
		t.Errorf("published data: %v", kept)
	}
}

// TestAllInOneClean merges the slivers of the boundary decoder.
func TestAllInOneClean(t *testing.T) {
	// the real edges of non-ai-no-vocals
	got := allInOneClean([]allinone.Segment{
		{Start: 0, End: 0.02, Label: "intro"},
		{Start: 0.02, End: 21.13, Label: "Chorus"},
		{Start: 21.13, End: 21.13, Label: "verse"},
		{Start: 21.13, End: 245.77, Label: "inst"},
		{Start: 245.77, End: 245.832, Label: "inst"},
	})

	if len(got) != 2 || got[0].Label != "chorus" || got[0].Start != 0 || got[0].End != 21.13 || got[1].Start != 21.13 || got[1].End != 245.832 {
		t.Fatalf("%+v", got)
	}

	// real silence around the music stays
	got = allInOneClean([]allinone.Segment{{Start: 0, End: 2.5, Label: "start"}, {Start: 2.5, End: 60, Label: "verse"}, {Start: 60, End: 63, Label: "end"}})
	if len(got) != 3 || got[0].Label != "start" || got[2].Label != "end" || structure.Type(got[0].Label) != section.Silence {
		t.Fatalf("%+v", got)
	}

	if got = allInOneClean([]allinone.Segment{{Start: 0, End: 0.1, Label: "start"}}); len(got) != 0 {
		t.Fatalf("%+v", got)
	}
}

// TestAllInOneUnknown keeps unknown values absent.
func TestAllInOneUnknown(t *testing.T) {
	// a track without a beat: one section, nothing else
	out := allInOneOutput(allInOneResult(t, `{"model":"harmonix-all","duration":12.5,"bpm":null,"beats":[],"downbeats":[],
		"beat_positions":[],"beat_strength":null,"downbeat_strength":null,"segments":[{"start":0,"end":12.5,"label":"inst"}]}`))

	for _, k := range []string{"bpm", "bpm_median", "beats_count", "bars_count", "time_signature", "beat_strength", "first_chorus_start"} {
		if _, ok := out.Features[k]; ok {
			t.Errorf("feature %s must be absent: %v", k, out.Features[k])
		}
	}
	if out.Features["chorus_count"] != 0 || out.Features["sections_count"] != 1 {
		t.Errorf("features: %v", out.Features)
	}
	if out.Partial || len(out.Warnings) != 1 || out.Data["beats"] != nil {
		t.Errorf("%+v", out)
	}

	// nothing at all is partial
	out = allInOneOutput(&allinone.Result{Model: "harmonix-all"})
	if !out.Partial || len(out.Warnings) != 2 || out.AudioSeconds != nil {
		t.Errorf("%+v", out)
	}

	// waltz bars and a pickup before the first downbeat
	out = allInOneOutput(&allinone.Result{
		Beats:         []float64{0.2, 0.7, 1.2, 1.7, 2.2, 2.7, 3.2, 3.7, 4.2},
		Downbeats:     []float64{0.7, 2.2, 3.7},
		BeatPositions: []int{3, 1, 2, 3, 1, 2, 3, 1, 2},
	})
	if out.Features["time_signature"] != "3/4" || out.Features["bars_count"] != 2 || out.Features["bpm_median"] != 120.0 {
		t.Errorf("waltz: %v", out.Features)
	}
	if _, ok := out.Features["bpm"]; ok {
		t.Errorf("bpm of the model must be absent: %v", out.Features)
	}
}

// TestAllInOneService runs ping and run against a fake service.
func TestAllInOneService(t *testing.T) {
	var status atomic.Int32
	var stems, full atomic.Int32
	status.Store(200)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer key" {
			t.Errorf("no key on %s", r.URL.Path)
		}

		code := int(status.Load())
		switch r.URL.Path {
		case "/readyz":
			if code != 200 {
				w.WriteHeader(503)
				io.WriteString(w, `{"status":"loading","model_loaded":false,"loading":true}`)
				return
			}
			io.WriteString(w, `{"status":"ready","model_loaded":true}`)
		case "/v1/analyze-stems":
			stems.Add(1)
			if err := r.ParseMultipartForm(1 << 20); err != nil || len(r.MultipartForm.File) != 4 {
				t.Errorf("stems form: %v", err)
			}
			if code == 422 {
				w.WriteHeader(422)
				io.WriteString(w, `{"error":{"code":"invalid_audio","message":"the stems differ in length"}}`)
				return
			}
			io.WriteString(w, strings.Replace(allInOneAnswer, `"separator":"htdemucs"`, `"separator":"uploaded_stems"`, 1))
		case "/v1/analyze":
			full.Add(1)
			b, _ := io.ReadAll(r.Body)
			if string(b) != "wav" {
				t.Errorf("body %q", b)
			}

			switch code {
			case 200, 422:
				io.WriteString(w, allInOneAnswer)
			case 429:
				w.WriteHeader(429)
				io.WriteString(w, `{"error":{"code":"busy","message":"another track is being analyzed"}}`)
			case 503:
				w.WriteHeader(503)
				io.WriteString(w, `{"error":{"code":"not_ready","message":"model is loading"}}`)
			case 413:
				w.WriteHeader(413)
				io.WriteString(w, `{"error":{"code":"too_long","message":"audio is longer than 1800 s"}}`)
			default:
				w.WriteHeader(code)
				io.WriteString(w, `{"error":{"code":"inference_failed","message":"RuntimeError: boom"}}`)
			}
		default:
			t.Errorf("path %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	dir := t.TempDir()
	file := func(name string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("wav"), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}

	a := NewAllInOne(ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "key"})
	ctx := context.Background()
	f := &audio.File{Path: file("audio_44100_stereo.wav"), Spec: audio.WAV44Stereo, Duration: 338.36}
	req := &providers.Request{Dir: dir}

	if a.Name() != "allinone" || a.Info().Audio[0].Name() != audio.WAV44Stereo.Name() || a.Info().After[0] != "demucs" || a.Check() != nil {
		t.Fatalf("%+v", a.Info())
	}

	if err := a.ping(ctx); err != nil {
		t.Fatal(err)
	}

	// the full file without demucs
	out, err := a.run(ctx, req, f)
	if err != nil || out.Features["bpm"] != 83.0 || out.Data["separator"] != "htdemucs" || full.Load() != 1 || stems.Load() != 0 {
		t.Fatalf("%+v %v", out, err)
	}

	// errors of the service keep their meaning
	for code, want := range map[int]string{
		429: models.CodeRateLimited, 503: models.CodeModelUnavailable, 413: models.CodeTooLong, 500: models.CodeInternal,
	} {
		status.Store(int32(code))

		_, err = a.run(ctx, req, f)

		var perr *models.ProviderError
		if !errors.As(err, &perr) || perr.Code != want {
			t.Errorf("http %d: %v, want %s", code, err, want)
		}
	}

	status.Store(503)
	if err = a.ping(ctx); err == nil || !strings.Contains(err.Error(), "loading") {
		t.Errorf("ping of a loading service: %v", err)
	}

	// the stems of demucs replace the separation, only those of htdemucs
	status.Store(200)
	full.Store(0)

	demucs := &models.ProviderResult{Provider: "demucs", Status: models.StatusComplete, Model: "htdemucs_ft"}
	demucs.Ensure().Artifacts = map[string]string{
		"bass": file("bass.wav"), "drums": file("drums.wav"), "other": file("other.wav"), "vocals": file("vocals.wav"),
	}
	req.Results = providers.NewResults()
	req.Results.Put(demucs)

	if out, err = a.run(ctx, req, f); err != nil || stems.Load() != 0 || full.Load() != 1 {
		t.Fatalf("stems of another model used: %v %v", out, err)
	}

	demucs.Model = "htdemucs"
	if out, err = a.run(ctx, req, f); err != nil || stems.Load() != 1 || full.Load() != 1 || out.Data["separator"] != "uploaded_stems" {
		t.Fatalf("stems not used: %+v %v", out, err)
	}

	// refused stems fall back to the full file, with a warning
	status.Store(422)
	if out, err = a.run(ctx, req, f); err != nil || stems.Load() != 2 || full.Load() != 2 || len(out.Warnings) != 1 {
		t.Fatalf("no fallback: %+v %v", out, err)
	}

	// a dead service is a transport error
	srv.Close()
	_, err = a.run(ctx, &providers.Request{}, f)

	var perr *models.ProviderError
	if !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable || !perr.Retryable {
		t.Errorf("dead service: %v", err)
	}
}

// TestAllInOneLive runs the adapter against a real service. Off unless
// ALLINONE_LIVE_URL is set; ALLINONE_LIVE_FILE is a 44.1 kHz stereo wav
// and ALLINONE_LIVE_STEMS an optional folder with the four htdemucs stems.
func TestAllInOneLive(t *testing.T) {
	url, path := os.Getenv("ALLINONE_LIVE_URL"), os.Getenv("ALLINONE_LIVE_FILE")
	if url == "" || path == "" {
		t.Skip("ALLINONE_LIVE_URL and ALLINONE_LIVE_FILE are not set")
	}

	a := NewAllInOne(ServiceConfig{Enabled: true, URL: url, APIKey: os.Getenv("ALLINONE_API_KEY")})
	if err := a.ping(context.Background()); err != nil {
		t.Fatal(err)
	}

	req := &providers.Request{Results: providers.NewResults()}
	if dir := os.Getenv("ALLINONE_LIVE_STEMS"); dir != "" {
		demucs := &models.ProviderResult{Provider: "demucs", Status: models.StatusComplete, Model: "htdemucs"}
		demucs.Ensure().Artifacts = map[string]string{}
		for _, name := range []string{"bass", "drums", "other", "vocals"} {
			demucs.Out.Artifacts[name] = filepath.Join(dir, name+".wav")
		}
		req.Results.Put(demucs)
	}

	out, err := a.run(context.Background(), req, &audio.File{Path: path, Spec: audio.WAV44Stereo})
	if err != nil {
		t.Fatal(err)
	}

	r := &models.ProviderResult{}
	parse(r, out, "allinone", "", 0)

	if len(r.Out.Beats) < 10 || len(r.Out.Downbeats) < 3 || len(r.Out.Structure) == 0 || out.Features["bpm"] == nil {
		t.Fatalf("too little: %d beats, %d downbeats, %d sections, %v", len(r.Out.Beats), len(r.Out.Downbeats), len(r.Out.Structure), out.Features)
	}

	b, _ := json.MarshalIndent(map[string]any{"features": out.Features, "data": dropLarge(out.Data), "warnings": out.Warnings, "structure": r.Out.Structure}, "", " ")
	t.Logf("%s", b)
}

// TestAllInOneTypes gives every label out as a section type.
func TestAllInOneTypes(t *testing.T) {
	out := allInOneOutput(allInOneResult(t, `{"model":"harmonix-all","duration":70,"bpm":null,"beats":[],"downbeats":[],
		"beat_positions":[],"beat_strength":null,"downbeat_strength":null,"segments":[
		{"start":0,"end":5,"label":"start"},{"start":5,"end":35,"label":"inst"},{"start":35,"end":65,"label":"chorus"},{"start":65,"end":70,"label":"end"}]}`))

	seq, _ := out.Data["section_sequence"].([]string)
	if strings.Join(seq, " ") != "silence instrumental chorus silence" {
		t.Errorf("sequence: %v", seq)
	}

	shares, _ := out.Features["section_shares"].(map[string]any)
	counts, _ := out.Features["section_counts"].(map[string]any)
	// the shares are of the whole track, the silence around the music included
	if shares["instrumental"] != 0.429 || shares["chorus"] != 0.429 || shares["silence"] != 0.143 || counts["silence"] != 2 || out.Features["chorus_count"] != 1 {
		t.Errorf("shares %v counts %v features %v", shares, counts, out.Features)
	}

	for _, it := range out.Data["structure"].([]any) {
		if l, _ := it.(map[string]any)["label"].(string); !section.Type(l).Valid() {
			t.Errorf("label %q is no section type", l)
		}
	}
}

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
	"strings"
	"sync/atomic"
	"testing"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/models/section"
	"github.com/angels-you/air/services/structure"
)

// songFormerAnswer is a real answer of the service in its container
// (SongFormer on CPU, window 60 s, track ai-100percent).
const songFormerAnswer = `{"provider":"songformer","duration":194.832,"segments":[
{"start":0,"end":14.521,"label":"intro","confidence":0.3884},
{"start":14.521,"end":27.241,"label":"chorus","confidence":0.6768},
{"start":27.241,"end":40.082,"label":"chorus","confidence":0.5732},
{"start":40.082,"end":52.802,"label":"bridge","confidence":0.2658},
{"start":52.802,"end":65.643,"label":"intro","confidence":0.3467},
{"start":65.643,"end":78.483,"label":"verse","confidence":0.5798},
{"start":78.483,"end":91.204,"label":"verse","confidence":0.5108},
{"start":91.204,"end":104.044,"label":"verse","confidence":0.3517},
{"start":104.044,"end":116.765,"label":"chorus","confidence":0.7157},
{"start":116.765,"end":129.605,"label":"chorus","confidence":0.5111},
{"start":129.605,"end":142.686,"label":"verse","confidence":0.3292},
{"start":142.686,"end":155.286,"label":"chorus","confidence":0.3},
{"start":155.286,"end":168.127,"label":"chorus","confidence":0.4381},
{"start":168.127,"end":181.207,"label":"instrumental","confidence":0.4494},
{"start":181.207,"end":193.568,"label":"chorus","confidence":0.4626},
{"start":193.568,"end":194.832,"label":"verse","confidence":0.478}],
"model":"SongFormer","version":"code 139b2aa3b14b, weights a75880ed1b73","device":"cpu","window_seconds":60,
"confidence_type":"mean_softmax_probability","processing_ms":207653}`

// structureResult decodes an answer like the client does.
func structureResult(t *testing.T, body string) *structure.Result {
	t.Helper()

	var r structure.Result
	if err := json.Unmarshal([]byte(body), &r); err != nil {
		t.Fatal(err)
	}

	return &r
}

// TestStructureOutput maps the real answer.
func TestStructureOutput(t *testing.T) {
	out := structureOutput(structureResult(t, songFormerAnswer))

	if out.Model != "SongFormer" || out.Version != "code 139b2aa3b14b, weights a75880ed1b73" || out.ElapsedMS != 207653 || out.Partial || len(out.Warnings) != 0 {
		t.Fatalf("%+v", out)
	}
	if out.AudioSeconds == nil || *out.AudioSeconds != 194.832 || out.Data["device"] != "cpu" {
		t.Fatalf("audio seconds %v, data %v", out.AudioSeconds, out.Data)
	}

	// neighbours with one label are one part of the song: 4 choruses, 3 verses
	f := out.Features
	if f["sections_count"] != 16 || f["chorus_count"] != 4 || f["verse_count"] != 3 || f["first_chorus_start"] != 14.521 {
		t.Errorf("features: %v", f)
	}

	shares, _ := f["section_shares"].(map[string]any)
	if shares["chorus"] != 0.456 || shares["verse"] != 0.271 || shares["intro"] != 0.14 || shares["bridge"] != 0.065 || shares["instrumental"] != 0.067 || len(shares) != 5 {
		t.Errorf("shares: %v", shares)
	}
	counts, _ := f["section_counts"].(map[string]any)
	if counts["chorus"] != 7 || counts["verse"] != 5 || counts["intro"] != 2 {
		t.Errorf("counts: %v", counts)
	}

	seq, _ := out.Data["section_sequence"].([]string)
	if strings.Join(seq, " ") != "intro chorus chorus bridge intro verse verse verse chorus chorus verse chorus chorus instrumental chorus verse" {
		t.Errorf("sequence: %v", seq)
	}
	if out.Data["section_confidence_type"] != "model_score" {
		t.Errorf("data: %v", out.Data)
	}

	// what parse reads: the structure of the report
	r := &models.ProviderResult{}
	parse(r, out, "songformer", "sha", 0)

	if len(r.Out.Structure) != 16 {
		t.Fatalf("structure: %+v", r.Out.Structure)
	}

	first, last := r.Out.Structure[0], r.Out.Structure[15]
	if first.Label != "intro" || first.Start != 0 || first.End != 14.521 || first.Confidence == nil || *first.Confidence != 0.3884 {
		t.Errorf("first: %+v", first)
	}
	if last.Label != "verse" || last.End != 194.832 {
		t.Errorf("last: %+v", last)
	}

	// the frame arrays stay out of the published data
	if kept := dropLarge(out.Data); kept["structure"] != nil || kept["section_sequence"] == nil {
		t.Errorf("published data: %v", kept)
	}
}

// TestStructureMinimal maps an answer with the three required fields.
func TestStructureMinimal(t *testing.T) {
	out := structureOutput(structureResult(t, `{"provider":"other","duration":190.5,"segments":[
		{"start":0,"end":14,"label":"Intro"},{"start":14,"end":42,"label":"verse"},{"start":42,"end":42,"label":"chorus"}]}`))

	if out.Partial || out.Model != "" || out.Features["sections_count"] != 2 || out.Features["chorus_count"] != 0 {
		t.Fatalf("%+v", out)
	}

	// the names of a model become the section types of the report
	typed := structureOutput(structureResult(t, `{"provider":"other","duration":40,"segments":[
		{"start":0,"end":10,"label":"start"},{"start":10,"end":20,"label":"pre-chorus"},{"start":20,"end":30,"label":"inst"},{"start":30,"end":40,"label":"drop"}]}`))
	res := &models.ProviderResult{}
	parse(res, typed, "other", "sha", 0)
	if s := res.Out.Structure; len(s) != 4 || s[0].Label != section.Silence || s[1].Label != section.Pre || s[2].Label != section.Instrumental || s[3].Label != section.Unknown {
		t.Fatalf("%+v", res.Out.Structure)
	}
	if _, ok := out.Features["first_chorus_start"]; ok {
		t.Error("no chorus: no first chorus")
	}
	if _, ok := out.Data["section_confidence_type"]; ok {
		t.Error("no confidence: no type of it")
	}

	list, _ := out.Data["structure"].([]any)
	one, _ := list[0].(map[string]any)
	if one["label"] != "intro" || one["end"] != 14.0 {
		t.Errorf("%v", one)
	}
	if _, ok := one["confidence"]; ok {
		t.Error("an unknown confidence must be absent")
	}

	// nothing found is partial, never an empty success
	out = structureOutput(&structure.Result{Provider: "other", Duration: 30})
	if !out.Partial || len(out.Warnings) != 1 || out.Data["structure"] != nil {
		t.Fatalf("%+v", out)
	}
}

// recognizer is a model with its own API behind the common interface.
type recognizer struct {
	path string
	err  error
}

func (a *recognizer) Structure(ctx context.Context, path string) (*structure.Result, error) {
	a.path = path
	if a.err != nil {
		return nil, a.err
	}

	return &structure.Result{Provider: "mine", Duration: 20, Segments: []structure.Segment{{Start: 0, End: 20, Label: structure.Chorus}}}, nil
}

// TestStructureRecognizer makes a provider of anything that finds sections.
func TestStructureRecognizer(t *testing.T) {
	rec := &recognizer{}
	a := NewStructure("mine", ServiceConfig{Enabled: true, URL: "http://mine:1"}, audio.WAV44Stereo, rec, nil)

	if a.Name() != "mine" || a.Info().Audio[0].Name() != audio.WAV44Stereo.Name() || len(a.Capabilities()) != 1 || a.Capabilities()[0] != models.CapabilityStructure {
		t.Fatalf("%+v", a.Info())
	}

	out, err := a.run(context.Background(), &providers.Request{}, &audio.File{Path: "/tmp/x.wav"})
	if err != nil || rec.path != "/tmp/x.wav" || out.Features["chorus_count"] != 1 {
		t.Fatalf("%+v %v", out, err)
	}

	rec.err = errors.New("dial tcp: connection refused")
	_, err = a.run(context.Background(), &providers.Request{}, &audio.File{Path: "/tmp/x.wav"})

	var e *models.ProviderError
	if !errors.As(err, &e) || e.Code != models.CodeProviderUnavailable {
		t.Fatalf("%v", err)
	}
}

// TestSongFormerService runs ping and run against a fake service.
func TestSongFormerService(t *testing.T) {
	var status atomic.Int32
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
				io.WriteString(w, `{"status":"loading","provider":"songformer","error":""}`)
				return
			}
			io.WriteString(w, `{"status":"ready","provider":"songformer","model":"SongFormer","device":"cpu"}`)
		case "/v1/structure":
			if b, _ := io.ReadAll(r.Body); string(b) != "wav" || r.Header.Get("Content-Type") != "application/octet-stream" {
				t.Errorf("body %q", b)
			}

			switch code {
			case 200:
				io.WriteString(w, songFormerAnswer)
			case 429:
				w.WriteHeader(429)
				io.WriteString(w, `{"error":{"code":"busy","message":"a track is being analyzed"}}`)
			case 503:
				w.WriteHeader(503)
				io.WriteString(w, `{"error":{"code":"not_ready","message":"models are loading"}}`)
			case 413:
				w.WriteHeader(413)
				io.WriteString(w, `{"error":{"code":"too_long","message":"audio is longer than 1800 s"}}`)
			case 422:
				w.WriteHeader(422)
				io.WriteString(w, `{"error":{"code":"too_short","message":"audio is shorter than 10 s"}}`)
			default:
				w.WriteHeader(code)
				io.WriteString(w, `{"error":{"code":"internal","message":"inference failed"}}`)
			}
		default:
			t.Errorf("path %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	dir := t.TempDir()
	path := filepath.Join(dir, "audio_24000_mono.wav")
	if err := os.WriteFile(path, []byte("wav"), 0o600); err != nil {
		t.Fatal(err)
	}

	a := NewSongFormer(ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "key"})
	ctx := context.Background()
	spec := audio.Spec{Codec: "wav", SampleRate: 24000, Channels: 1}
	f := &audio.File{Path: path, Spec: spec, Duration: 194.832}
	req := &providers.Request{Dir: dir}

	// the whole track in the rate of the encoders, and no wait for demucs
	if a.Name() != "songformer" || a.Info().Audio[0].Name() != spec.Name() || len(a.Info().After) != 0 || a.Check() != nil {
		t.Fatalf("%+v", a.Info())
	}

	if err := a.ping(ctx); err != nil {
		t.Fatal(err)
	}

	out, err := a.run(ctx, req, f)
	if err != nil || out.Features["sections_count"] != 16 || out.Model != "SongFormer" {
		t.Fatalf("%+v %v", out, err)
	}

	// errors of the service keep their meaning
	for code, want := range map[int]string{
		429: models.CodeRateLimited, 503: models.CodeModelUnavailable, 413: models.CodeTooLong,
		422: models.CodeTooShort, 500: models.CodeInternal,
	} {
		status.Store(int32(code))

		_, err := a.run(ctx, req, f)

		var e *models.ProviderError
		if !errors.As(err, &e) || e.Code != want {
			t.Errorf("status %d: %v, want %s", code, err, want)
		}
	}

	// a model that is still loading is not ready
	status.Store(503)
	if err := a.ping(ctx); err == nil {
		t.Error("ping must fail while the model loads")
	}

	// no URL: not configured
	if NewSongFormer(ServiceConfig{Enabled: true}).Check() == nil {
		t.Error("check must fail without a URL")
	}
}

package local

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	demucs "github.com/angels-you/air/services/demucs/client"
)

// demucsResult decodes the fixture the way the client does and adds the files.
func demucsResult(t *testing.T, answer string) *demucs.Result {
	t.Helper()

	r := &demucs.Result{Files: map[string]string{}}
	if err := json.Unmarshal([]byte(answer), &r.Manifest); err != nil {
		t.Fatal(err)
	}

	for _, s := range r.Stems {
		r.Files[s.Name] = filepath.Join("/job/stems", s.File)
	}

	return r
}

// demucsArchive is the ZIP the service answers: the manifest and its
// stems, sized as the manifest says.
func demucsArchive(t *testing.T, answer string) []byte {
	t.Helper()

	var m demucs.Manifest
	if err := json.Unmarshal([]byte(answer), &m); err != nil {
		t.Fatal(err)
	}

	// small files: the test does not need the audio
	for i := range m.Stems {
		m.Stems[i].Bytes = 44 + int64(i)
	}

	raw, _ := json.Marshal(m)

	var b bytes.Buffer
	z := zip.NewWriter(&b)
	f, _ := z.Create("manifest.json")
	f.Write(raw)
	for _, s := range m.Stems {
		f, _ := z.CreateHeader(&zip.FileHeader{Name: s.File, Method: zip.Store})
		f.Write(bytes.Repeat([]byte{1}, int(s.Bytes)))
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}

	return b.Bytes()
}

// demucsJob is a job folder with a prepared file.
func demucsJob(t *testing.T) (*providers.Request, *audio.File) {
	t.Helper()

	dir := t.TempDir()
	path := filepath.Join(dir, "audio_44100_stereo.wav")
	os.WriteFile(path, []byte("RIFF-not-really"), 0o600)

	return &providers.Request{Dir: dir, SHA256: "abc", Results: providers.NewResults()},
		&audio.File{Path: path, Spec: audio.WAV44Stereo, Duration: 338.36}
}

// TestDemucsOutput maps a real answer of the service (track
// non-ai-russian-female-vocal, vocal segments cut to three).
func TestDemucsOutput(t *testing.T) {
	r := demucsResult(t, demucsAnswer)

	out, err := demucsOutput(r)
	if err != nil {
		t.Fatal(err)
	}

	if out.Model != "htdemucs" || out.Version != "demucs 4.0.1" || out.Partial || out.ElapsedMS != int64(r.ProcessingSeconds*1000+0.5) {
		t.Fatalf("%+v", out)
	}
	if out.AudioSeconds == nil || *out.AudioSeconds != 338.36 {
		t.Fatal("audio seconds", out.AudioSeconds)
	}

	// the five stems, as files of the stems folder
	if len(out.Artifacts) != 5 {
		t.Fatal(out.Artifacts)
	}
	for _, name := range []string{"vocals", "drums", "bass", "other", "instrumental"} {
		if out.Artifacts[name] != "/job/stems/"+name+".wav" {
			t.Errorf("artifact %s: %q", name, out.Artifacts[name])
		}
	}

	// the keys the aggregate reads, and the shares sum to one
	sum := 0.0
	for _, k := range []string{"vocals_energy_ratio", "drums_energy_ratio", "bass_energy_ratio", "other_energy_ratio"} {
		v, ok := out.Features[k].(float64)
		if !ok || v <= 0 || v >= 1 {
			t.Errorf("%s: %v", k, out.Features[k])
		}
		sum += v
	}
	if sum < 0.999 || sum > 1.001 {
		t.Errorf("energy shares sum to %v", sum)
	}

	if v, _ := out.Features["vocal_presence"].(float64); v < 0.3 || v > 1 {
		t.Errorf("vocal_presence of a vocal track: %v", out.Features["vocal_presence"])
	}
	if out.Features["vocals_detected"] != true {
		t.Errorf("vocals_detected: %v", out.Features["vocals_detected"])
	}
	for _, k := range []string{"vocals_rms_dbfs", "vocals_peak_dbfs", "instrumental_rms_dbfs", "vocals_to_instrumental_db", "vocals_first_seconds", "vocals_last_seconds", "vocals_active_seconds", "vocal_segments_count", "drums_active_ratio"} {
		if _, ok := out.Features[k].(float64); !ok {
			t.Errorf("feature %s is missing", k)
		}
	}

	// data: nothing parse() would read as tags, lyrics or structure
	for _, k := range []string{"vocals", "tags", "lyrics", "structure", "beats", "genres"} {
		if _, ok := out.Data[k]; ok {
			t.Errorf("data key %s would be parsed as a typed result", k)
		}
	}

	segments, _ := out.Data["vocal_segments"].([]any)
	if len(segments) != 3 {
		t.Fatalf("vocal_segments: %v", out.Data["vocal_segments"])
	}
	first, _ := segments[0].(map[string]any)
	if first["start"] != out.Features["vocals_first_seconds"] {
		t.Errorf("first segment %v, vocals_first_seconds %v", first, out.Features["vocals_first_seconds"])
	}

	if out.Data["sample_rate"] != 44100 || out.Data["bits"] != 16 || out.Data["thresholds"] == nil || out.Data["settings"] == nil {
		t.Errorf("data: %v", out.Data)
	}
	// the instrumental of this loud master peaks over full scale: gain 0.877 for all the stems
	if len(out.Warnings) != 1 || !strings.Contains(out.Warnings[0], "1.14 dB") || out.Data["gain"] != 0.877161 {
		t.Errorf("warnings: %v, gain %v", out.Warnings, out.Data["gain"])
	}
}

// TestDemucsOutputUnknown keeps unknown values absent and refuses a broken answer.
func TestDemucsOutputUnknown(t *testing.T) {
	// a silent track: no shares and no levels
	r := demucsResult(t, demucsAnswer)
	for _, k := range []string{"vocals_energy_ratio", "vocals_rms_dbfs", "vocals_first_seconds"} {
		r.Features[k] = nil
	}
	r.Features["vocal_presence"] = 0.0
	r.Features["vocals_detected"] = false
	r.Gain = 0.5

	out, err := demucsOutput(r)
	if err != nil {
		t.Fatal(err)
	}

	for _, k := range []string{"vocals_energy_ratio", "vocals_rms_dbfs", "vocals_first_seconds"} {
		if _, ok := out.Features[k]; ok {
			t.Errorf("%s must be absent, not %v", k, out.Features[k])
		}
	}
	if out.Features["vocal_presence"] != 0.0 || out.Features["vocals_detected"] != false {
		t.Errorf("a measured zero must stay: %v", out.Features)
	}
	if len(out.Warnings) != 1 || !strings.Contains(out.Warnings[0], "6.02 dB") {
		t.Errorf("warnings: %v", out.Warnings)
	}

	// a stem is missing
	r = demucsResult(t, demucsAnswer)
	delete(r.Files, "instrumental")
	if _, err := demucsOutput(r); err == nil {
		t.Error("an answer without the instrumental must fail")
	}

	// no features
	r = demucsResult(t, demucsAnswer)
	r.Features = nil
	if _, err := demucsOutput(r); err == nil {
		t.Error("an answer without features must fail")
	}
}

// TestDemucsService runs the adapter against a fake service: ping, a
// separation unpacked into the stems folder of the job, and the errors.
func TestDemucsService(t *testing.T) {
	archive := demucsArchive(t, demucsAnswer)
	mode := "ok"

	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer secret" {
			t.Error("no token", r.URL.Path)
		}

		if r.URL.Path == "/readyz" {
			w.Write([]byte(`{"status":"ready","model":"htdemucs","device":"cpu","version":"demucs 4.0.1","sample_rate":44100,"channels":2}`))
			return
		}

		body, _ := io.ReadAll(r.Body)
		if r.URL.Path != "/v1/separate" || r.URL.Query().Get("format") != "wav" || r.URL.Query().Get("bits") != "16" || string(body) != "RIFF-not-really" {
			t.Error("unexpected request", r.URL, string(body))
		}

		switch mode {
		case "ok":
			w.Header().Set("Content-Type", "application/zip")
			w.Write(archive)
		case "garbage":
			w.Header().Set("Content-Type", "application/zip")
			w.Write([]byte("not a zip"))
		case "busy":
			w.WriteHeader(http.StatusTooManyRequests)
			w.Write([]byte(`{"code":"busy","message":"Worker busy; retry later"}`))
		case "short":
			w.WriteHeader(http.StatusUnprocessableEntity)
			w.Write([]byte(`{"code":"too_short","message":"Audio is shorter than 1.0 s"}`))
		case "long":
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			w.Write([]byte(`{"code":"too_long","message":"Audio is longer than 1800 s"}`))
		case "broken":
			w.WriteHeader(http.StatusInternalServerError)
			w.Write([]byte(`{"code":"internal","message":"Separation failed"}`))
		}
	}))
	defer s.Close()

	cfg := ServiceConfig{Enabled: true, URL: s.URL, APIKey: "secret", Model: "htdemucs"}
	a := NewDemucs(cfg)
	ctx := context.Background()

	if err := a.ping(ctx); err != nil {
		t.Fatal("ping:", err)
	}

	// the whole provider: the stems end in the job folder and whisper finds the vocals
	req, f := demucsJob(t)
	a.input = func(context.Context, *providers.Request, *Service) (*audio.File, string, error) {
		return f, "original", nil
	}

	r, err := a.Analyze(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != models.StatusComplete || r.Model != "htdemucs" || r.Version != "demucs 4.0.1" || r.Features["vocal_presence"] == nil {
		t.Fatalf("%+v", r)
	}

	for _, name := range []string{"vocals", "drums", "bass", "other", "instrumental"} {
		p := r.Out.Artifacts[name]
		if p != filepath.Join(req.Dir, "stems", name+".wav") {
			t.Errorf("artifact %s: %q", name, p)
		}
		if st, err := os.Stat(p); err != nil || st.Size() < 44 {
			t.Errorf("stem %s: %v", name, err)
		}
	}

	list, _ := os.ReadDir(filepath.Join(req.Dir, "stems"))
	if len(list) != 5 {
		t.Errorf("stems folder holds %d files, want 5 (no archive left)", len(list))
	}

	req.Results.Put(r)
	if req.Results.Artifact("demucs", "vocals") != filepath.Join(req.Dir, "stems", "vocals.wav") {
		t.Error("the vocals stem is not found the way whisper asks for it")
	}

	// errors of the service
	cases := map[string]struct {
		code  string
		retry bool
	}{
		"busy":    {models.CodeRateLimited, true},
		"short":   {models.CodeTooShort, false},
		"long":    {models.CodeTooLong, false},
		"broken":  {models.CodeInternal, true},
		"garbage": {models.CodeBadResponse, false},
	}
	for name, want := range cases {
		mode = name
		req, f := demucsJob(t)

		_, err := a.run(ctx, req, f)

		var perr *models.ProviderError
		if !errors.As(err, &perr) || perr.Code != want.code || perr.Retryable != want.retry {
			t.Errorf("%s: %v", name, err)
		}
		if list, _ := os.ReadDir(filepath.Join(req.Dir, "stems")); len(list) != 0 {
			t.Errorf("%s: %d files left in the stems folder", name, len(list))
		}
	}

	// another model than the configured one, and a dead service
	b := NewDemucs(ServiceConfig{URL: s.URL, APIKey: "secret", Model: "htdemucs_ft"})
	if err := b.ping(ctx); err == nil || !strings.Contains(err.Error(), "htdemucs_ft") {
		t.Error("ping must refuse another model:", err)
	}

	s.Close()
	if err := a.ping(ctx); err == nil {
		t.Error("ping of a dead service must fail")
	}

	req, f = demucsJob(t)
	_, err = a.run(ctx, req, f)
	var perr *models.ProviderError
	if !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable || !perr.Retryable {
		t.Errorf("dead service: %v", err)
	}
}

// TestDemucsStemLimit sizes the cap of one stem from the sent duration.
func TestDemucsStemLimit(t *testing.T) {
	if demucsStemLimit(0) != 0 {
		t.Error("unknown duration must keep the default of the client")
	}

	// 245.832 s of 16 bit stereo are 43364812 bytes in the real answer
	if got := demucsStemLimit(245.832); got < 43364812 || got > 43364812+2*176400+1<<16 {
		t.Errorf("limit %d", got)
	}
}

// demucsAnswer is manifest.json of a real answer of the service (docker
// image, linux/arm64): track non-ai-russian-female-vocal (338 s, htdemucs on
// cpu), vocal segments cut to the first three.
const demucsAnswer = `{
 "model": "htdemucs",
 "version": "demucs 4.0.1",
 "torch": "2.5.1",
 "device": "cpu",
 "format": "wav",
 "bits": 16,
 "sample_rate": 44100,
 "channels": 2,
 "duration_seconds": 338.36,
 "gain": 0.877161,
 "shifts": 0,
 "overlap": 0.25,
 "segment": null,
 "block_seconds": 60,
 "processing_seconds": 256.304,
 "features": {
  "bass_active_ratio": 1,
  "bass_energy_ratio": 0.3143,
  "bass_peak_dbfs": -7.82,
  "bass_rms_dbfs": -18.31,
  "drums_active_ratio": 1,
  "drums_energy_ratio": 0.3132,
  "drums_peak_dbfs": 0.49,
  "drums_rms_dbfs": -18.33,
  "instrumental_peak_dbfs": 1.13,
  "instrumental_rms_dbfs": -13.52,
  "other_active_ratio": 1,
  "other_energy_ratio": 0.2387,
  "other_peak_dbfs": -1.29,
  "other_rms_dbfs": -19.51,
  "vocal_presence": 0.8404,
  "vocal_presence_audible": 0.8579,
  "vocal_segments_count": 11,
  "vocals_active_rms_dbfs": -21.32,
  "vocals_active_seconds": 284.36,
  "vocals_active_to_instrumental_db": -7.93,
  "vocals_detected": true,
  "vocals_energy_ratio": 0.1338,
  "vocals_first_seconds": 16.6,
  "vocals_last_seconds": 338.36,
  "vocals_peak_dbfs": -0.27,
  "vocals_rms_dbfs": -22.02,
  "vocals_to_instrumental_db": -8.49
 },
 "data": {
  "thresholds": {
   "active_floor_dbfs": -50,
   "vocal_below_mix_db": 15,
   "vocal_floor_dbfs": -40,
   "vocal_join_seconds": 1,
   "vocal_min_seconds": 1,
   "vocal_smooth_seconds": 0.5,
   "vocals_min_presence": 0.05,
   "window_seconds": 0.1
  },
  "vocal_segments": [
   {
    "end": 22.1,
    "start": 16.6
   },
   {
    "end": 37.4,
    "start": 32.5
   },
   {
    "end": 39.6,
    "start": 38.6
   }
  ],
  "vocal_segments_truncated": false
 },
 "stems": [
  {
   "name": "vocals",
   "file": "vocals.wav",
   "bytes": 59686748
  },
  {
   "name": "drums",
   "file": "drums.wav",
   "bytes": 59686748
  },
  {
   "name": "bass",
   "file": "bass.wav",
   "bytes": 59686748
  },
  {
   "name": "other",
   "file": "other.wav",
   "bytes": 59686748
  },
  {
   "name": "instrumental",
   "file": "instrumental.wav",
   "bytes": 59686748
  }
 ]
}`

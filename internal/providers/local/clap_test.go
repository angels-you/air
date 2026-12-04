package local

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/models"
	clap "github.com/angels-you/air/services/clap/client"
)

// clapResult decodes the fixture the way the client does.
func clapResult(t *testing.T) *clap.Result {
	t.Helper()

	var r clap.Result
	err := json.Unmarshal([]byte(clapAnswer), &r)
	if err != nil {
		t.Fatal(err)
	}

	return &r
}

// clapFiles makes a prompts folder with two dictionaries and an audio file.
func clapFiles(t *testing.T) (string, *audio.File) {
	t.Helper()

	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "genres.json"), []byte(`{"version":"1","labels":[{"label":"pop","prompt":"pop music"}]}`), 0o600)
	os.WriteFile(filepath.Join(dir, "moods.json"), []byte(`{"version":"1","labels":[{"label":"happy","prompt":"happy music"}]}`), 0o600)

	path := filepath.Join(dir, "audio_48000_mono.wav")
	os.WriteFile(path, []byte("RIFF-not-really"), 0o600)

	return dir, &audio.File{Path: path, Spec: audio.WAV48Mono, Duration: 201.4}
}

// TestCLAPOutput maps a real answer of the service (see clapAnswer).
func TestCLAPOutput(t *testing.T) {
	r := clapResult(t)
	out := clapOutput(r, true)

	if out.Model != "laion/larger_clap_music_and_speech" || out.Version != "195c3a3e68faebb3e2088b9a79e79b43ddbda76b" || out.Partial || out.ElapsedMS != r.ElapsedMS {
		t.Fatalf("%+v", out)
	}

	if out.AudioSeconds == nil || *out.AudioSeconds != r.DurationSeconds {
		t.Fatal("audio seconds", out.AudioSeconds)
	}

	// tags: every dictionary, best first, scores are cosines
	if out.Data["score_type"] != "cosine_similarity" {
		t.Fatal(out.Data["score_type"])
	}

	for _, name := range clapDictionaries {
		list, _ := out.Data[name].([]any)
		if len(list) == 0 {
			t.Fatal("no tags of", name)
		}

		last := 2.0
		for _, item := range list {
			m := item.(map[string]any)
			score, support := m["score"].(float64), m["support"].(float64)
			if m["label"] == "" || score > last || score < -1 || score > 1 || support < 0 || support > 1 {
				t.Fatal(name, m)
			}
			last = score
		}
	}

	if out.Features["segments"] != r.SegmentsUsed || out.Features["segment_seconds"] != 10.0 || out.Features["segment_overlap"] != 2.0 || out.Features["segment_cohesion_mean"] != r.Cohesion.Mean {
		t.Fatal(out.Features)
	}

	// the track vector and the two windows of the fixture
	if len(out.Embeddings) != 3 {
		t.Fatal(len(out.Embeddings))
	}

	e := out.Embeddings[0]
	if e.Type != models.EmbeddingAudio || e.Dimensions != 512 || len(e.Vector) != 512 || e.Normalized == nil || !*e.Normalized || e.Aggregation != "mean_pooling" || e.Segments != r.SegmentsUsed || e.Segment != nil {
		t.Fatalf("%+v", e)
	}

	var norm float64
	for _, x := range e.Vector {
		norm += float64(x) * float64(x)
	}
	if math.Abs(norm-1) > 1e-3 {
		t.Fatal("not a unit vector", norm)
	}

	s := out.Embeddings[2]
	if s.Type != models.EmbeddingAudioSegments || s.Aggregation != "none" || s.Segment == nil || s.Segment.Start != 8 || s.Segment.End != 18 || len(s.Vector) != 512 {
		t.Fatalf("%+v", s.Segment)
	}

	// the common parser reads the tags and names the model of the vectors
	res := &models.ProviderResult{}
	parse(res, out, "clap", "sha", 0)
	if res.Out.Tags == nil || len(res.Out.Tags.Genres) == 0 || len(res.Out.Tags.Eras) == 0 || res.Out.Tags.Vocals[0].ScoreType != "cosine_similarity" || res.Out.Tags.Moods[0].Score == nil {
		t.Fatalf("%+v", res.Out.Tags)
	}

	if len(res.Out.Embeddings) != 3 || res.Out.Embeddings[0].Provider != "clap" || res.Out.Embeddings[0].SourceHash != "sha" || res.Out.Embeddings[0].Version != r.Revision {
		t.Fatalf("%+v", res.Out.Embeddings[0])
	}
}

// TestCLAPOutputWithoutEmbeddings leaves the vectors out when the job
// does not want them and keeps the tags.
func TestCLAPOutputWithoutEmbeddings(t *testing.T) {
	out := clapOutput(clapResult(t), false)
	if len(out.Embeddings) != 0 || out.Data["genres"] == nil || out.Partial {
		t.Fatalf("%+v", out)
	}
}

// TestCLAPOutputInvalid drops vectors that are not valid and never
// reports absent values as zeros.
func TestCLAPOutputInvalid(t *testing.T) {
	r := clapResult(t)
	r.Embedding[3] = float32(math.NaN())
	out := clapOutput(r, true)
	if len(out.Embeddings) != 0 || !out.Partial || len(out.Warnings) == 0 {
		t.Fatalf("%+v", out.Warnings)
	}

	r = clapResult(t)
	r.Segments[1].Embedding = r.Segments[1].Embedding[:10]
	out = clapOutput(r, true)
	if len(out.Embeddings) != 2 || !out.Partial {
		t.Fatal(len(out.Embeddings), out.Partial)
	}

	// an answer without tags, windows and duration
	out = clapOutput(&clap.Result{Info: clap.Info{Model: "m", Revision: "r", Dimensions: 2}, Normalized: true, Embedding: []float32{1, 0}}, true)
	if len(out.Data) != 0 || len(out.Features) != 0 || out.AudioSeconds != nil || len(out.Embeddings) != 1 || out.Embeddings[0].Segments != 0 {
		t.Fatalf("%+v", out)
	}
}

// TestCLAPRun sends the file, the windows of the configuration and the
// dictionaries, and maps the answer.
func TestCLAPRun(t *testing.T) {
	dir, f := clapFiles(t)

	var got clap.Options
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.Write([]byte(`{"status":"ok"}`))
			return
		}

		file, _, err := r.FormFile("audio")
		if err != nil {
			t.Error(err)
			return
		}

		body, _ := io.ReadAll(file)
		if string(body) != "RIFF-not-really" || r.Header.Get("Authorization") != "Bearer secret" {
			t.Error("bad upload")
		}

		got = clap.Options{}
		json.Unmarshal([]byte(r.FormValue("options")), &got)
		w.Write([]byte(clapAnswer))
	}))
	defer srv.Close()

	cfg := CLAPConfig{
		ServiceConfig:  ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "secret", Model: "other/model"},
		SegmentSeconds: 10, SegmentOverlap: 2, ReturnSegments: true, PromptsDir: dir,
	}
	a := NewCLAP(cfg)

	err := a.ping(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	req := &providers.Request{Options: models.DefaultOptions()}
	out, err := a.run(context.Background(), req, f)
	if err != nil {
		t.Fatal(err)
	}

	if got.SegmentSeconds != 10 || got.SegmentOverlap == nil || *got.SegmentOverlap != 2 || !got.IncludeSegments || len(got.Dictionaries) != 2 || got.Dictionaries["moods"][0].Prompt != "happy music" {
		t.Fatalf("%+v", got)
	}

	// four dictionaries are not in the folder, the model is not the configured one
	text := strings.Join(out.Warnings, "\n")
	if !out.Partial || !strings.Contains(text, "vocals.json") || !strings.Contains(text, "CLAP_MODEL") || len(out.Embeddings) != 3 {
		t.Fatal(out.Partial, text, len(out.Embeddings))
	}

	// a job without audio embeddings asks for no window vectors
	req.Options.AudioEmbeddings = false
	out, err = a.run(context.Background(), req, f)
	if err != nil || got.IncludeSegments || len(out.Embeddings) != 0 {
		t.Fatal(err, got.IncludeSegments, len(out.Embeddings))
	}
}

// TestCLAPErrors maps the error answers of the service.
func TestCLAPErrors(t *testing.T) {
	dir, f := clapFiles(t)

	status, body := 0, ""
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(status)
		w.Write([]byte(body))
	}))

	a := NewCLAP(CLAPConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: srv.URL}, SegmentSeconds: 10, SegmentOverlap: 2, PromptsDir: dir})
	req := &providers.Request{Options: models.DefaultOptions()}

	for _, c := range []struct {
		status int
		body   string
		code   string
		retry  bool
	}{
		{429, `{"error":{"code":"busy","message":"CLAP is busy, retry later"}}`, models.CodeRateLimited, true},
		{422, `{"error":{"code":"too_short","message":"audio is shorter than 1 second"}}`, models.CodeTooShort, false},
		{422, `{"error":{"code":"invalid_audio","message":"invalid or unsupported audio"}}`, models.CodeInvalidAudio, false},
		{413, `{"error":{"code":"too_long","message":"audio is longer than 1800 seconds"}}`, models.CodeTooLong, false},
		{503, `starting`, models.CodeModelUnavailable, false},
		{500, `{"error":{"code":"internal","message":"no valid track embedding"}}`, models.CodeInternal, true},
	} {
		status, body = c.status, c.body

		_, err := a.run(context.Background(), req, f)
		var e *models.ProviderError
		if !errors.As(err, &e) || e.Code != c.code || e.Retryable != c.retry {
			t.Errorf("%d: %v", c.status, err)
		}
	}

	// ping: an error status, then a dead service
	status, body = 503, "starting"
	if a.ping(context.Background()) == nil {
		t.Error("ping passed on 503")
	}

	srv.Close()
	if a.ping(context.Background()) == nil {
		t.Error("ping passed on a dead service")
	}

	_, err := a.run(context.Background(), req, f)
	var e *models.ProviderError
	if !errors.As(err, &e) || e.Code != models.CodeProviderUnavailable || !e.Retryable {
		t.Error(err)
	}

	// a vector of a wrong length is an error, not a result
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Write([]byte(`{"model":"m","dimensions":512,"normalized":true,"embedding":[1,0]}`))
	}))
	defer bad.Close()

	a = NewCLAP(CLAPConfig{ServiceConfig: ServiceConfig{URL: bad.URL}, PromptsDir: dir})
	_, err = a.run(context.Background(), req, f)
	if err == nil {
		t.Error("a short vector was accepted")
	}
}

// TestCLAPLive runs a real file through a running service:
// CLAP_LIVE_URL=http://127.0.0.1:8080 CLAP_LIVE_FILE=/path/audio_48000_mono.wav PROMPTS_DIR=prompts
func TestCLAPLive(t *testing.T) {
	url, path := os.Getenv("CLAP_LIVE_URL"), os.Getenv("CLAP_LIVE_FILE")
	if url == "" || path == "" {
		t.Skip("CLAP_LIVE_URL and CLAP_LIVE_FILE are not set")
	}

	a := NewCLAP(CLAPConfig{ServiceConfig: ServiceConfig{Enabled: true, URL: url}, SegmentSeconds: 10, SegmentOverlap: 2, ReturnSegments: true})

	err := a.ping(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	out, err := a.run(context.Background(), &providers.Request{Options: models.DefaultOptions()}, &audio.File{Path: path, Spec: audio.WAV48Mono})
	if err != nil {
		t.Fatal(err)
	}

	res := &models.ProviderResult{}
	parse(res, out, "clap", "sha", 0)
	if out.Partial || res.Out.Tags == nil || len(res.Out.Tags.Genres) == 0 || len(res.Out.Tags.Vocals) == 0 || len(res.Out.Embeddings) < 2 || res.Out.Embeddings[0].Dimensions != 512 {
		t.Fatalf("partial %v warnings %v embeddings %d", out.Partial, out.Warnings, len(res.Out.Embeddings))
	}

	t.Logf("%s@%s %dms features %v", out.Model, out.Version, out.ElapsedMS, out.Features)
	for _, name := range clapDictionaries {
		t.Logf("%s %v", name, out.Data[name].([]any)[:3])
	}
	t.Logf("embeddings %d: %s %d values, %s %+v", len(res.Out.Embeddings), res.Out.Embeddings[0].Type, len(res.Out.Embeddings[0].Vector), res.Out.Embeddings[1].Type, *res.Out.Embeddings[1].Segment)
}

// clapAnswer is a real answer of the service for a 213 second pop track
// with a female vocal: vectors rounded to 5 digits, the first two of 27
// windows, the top five labels of every dictionary.
const clapAnswer = `{"service_version":"2.0.0","model":"laion/larger_clap_music_and_speech","revision":"195c3a3e68faebb3e2088b9a79e79b43ddbda76b","dimensions":512,"device":"cpu","sample_rate":48000,"window_seconds":10,"cached_prompts":266,"duration_seconds":213.333,"segment_seconds":10,"segment_overlap":2,"segments_used":27,"normalized":true,"aggregation":"mean_pooling","embedding":[-0.00445,0.01926,-0.02463,-0.01369,0.01838,0.00065,-0.02291,-0.00482,-0.10008,-0.0769,-0.06671,0.07283,0.05063,0.00329,-0.00732,0.06327,-0.11092,0.04118,0.08295,0.10273,-0.05699,0.01516,-0.00955,-0.00839,-0.04035,-0.00356,0.09307,-0.00782,-0.05776,-0.06913,-0.007,0.05194,0.04764,-0.02175,-0.01655,0.03923,0.0475,0.01542,0.1037,0.05681,0.03268,0.02239,-0.01864,0.02346,0.01892,0.0227,-0.0097,-0.02616,-0.03722,-0.01376,-0.04563,-0.03772,0.04778,-0.08667,-0.07839,-0.0106,-0.00915,0.0371,0.05448,0.02889,-0.06102,-0.05758,0.02024,0.03475,-0.04084,-3e-05,0.03185,0.06519,0.00436,-0.04222,-0.04655,-0.04622,0.07751,0.02107,-0.03119,-0.00317,0.04728,-0.11213,-0.03942,-0.04975,-0.08042,0.01542,-0.09144,-0.02419,-0.02371,-0.01385,-0.02638,0.00799,0.01542,-0.02574,0.02889,0.1007,-0.02682,-0.00942,0.02878,-0.02122,0.02376,-0.03618,-0.00735,-0.04203,-0.08405,0.04161,-0.01876,-0.0226,0.0431,0.00672,-0.06293,-0.08487,-0.02472,-0.01114,-0.01727,-0.01762,0.0403,-0.02081,0.003,0.00854,-0.05337,0.03282,-0.04961,-0.01187,-0.0042,0.01908,0.03539,-0.02235,-0.07899,0.01068,-0.0156,-0.02726,-0.04291,-0.03766,0.01537,0.03402,0.04478,0.01696,0.0062,-0.06177,-0.06701,0.01162,0.02221,-0.08795,0.01371,-0.01304,-0.00943,0.03084,0.03058,0.01023,0.02906,-0.01728,-0.02559,-0.04765,0.00793,-0.0657,-0.0444,-0.0142,0.05066,-0.0646,0.01301,0.03337,-0.01228,0.02488,-0.04001,0.06638,0.07186,-0.01044,-0.04591,0.0597,0.0127,-0.03504,0.04722,-0.09792,-0.00337,-0.08058,0.03826,0.03788,0.00348,-0.0578,0.01038,0.0172,-0.01042,-0.01646,0.04568,-0.02598,0.05563,-0.0429,0.07408,-0.04297,0.00793,0.05277,-0.05796,-0.06509,-0.02306,-0.04726,-0.08114,0.0399,0.04092,0.05854,0.04669,0.03582,-0.02037,-0.04507,0.0303,-0.07018,0.02676,-0.01483,0.02826,0.02614,-0.00991,-0.06172,0.01894,0.00996,-0.08299,0.03575,-0.03229,0.001,0.01796,-0.01982,-0.02995,0.0311,-0.00372,0.01551,0.05202,-0.023,-0.07735,0.01485,0.01463,-0.01914,0.03642,-0.07788,-0.00371,-0.01531,0.02699,-0.04588,0.04588,0.01625,-0.06079,0.03388,0.05682,-0.03872,-0.02852,-0.00101,0.03779,0.04937,-0.00075,-0.0542,0.01388,0.04342,0.04441,0.00675,0.03061,0.02662,0.00808,-0.02985,0.00857,0.05948,-0.05336,-0.03087,0.00747,0.02973,-0.06679,0.0124,-0.01073,0.07921,0.06114,0.05793,0.03546,0.01826,0.08431,0.04425,0.05143,0.03256,0.04429,0.06376,-0.039,0.01688,-0.07343,-0.01065,-0.01755,-0.08156,-0.05609,-0.02865,0.05705,0.00412,-0.03343,0.03352,-0.05846,0.00249,0.00993,0.02942,-0.01439,-0.02003,0.0238,0.13828,-0.02237,0.00811,-0.02317,-0.07598,0.01969,-0.00426,0.03186,-0.01306,-0.05297,0.06048,0.05498,-0.057,-0.0135,-0.01032,-0.02864,0.00787,-0.06785,0.05308,-0.05733,0.00501,0.01234,0.06155,-0.04841,-0.0322,-0.04883,-0.06775,0.03089,0.00456,-0.00139,-0.03081,-0.08804,-0.03968,0.03641,-0.00653,-0.06644,0.03337,-0.06639,0.02982,-0.03822,0.01177,-0.03078,0.00405,0.05216,0.00164,-0.04621,0.03102,-0.05073,0.08167,0.04453,-0.00715,-0.0031,0.03789,-0.0595,-0.02197,-0.07104,0.06583,0.03353,0.04652,0.0056,-0.07231,-0.00237,-0.00689,0.07527,0.00817,-0.01077,0.08111,-0.01791,-0.03399,0.10765,0.04017,-0.06334,-0.03386,0.00664,-0.03179,0.04917,0.01303,0.06749,-0.00724,-0.01979,-0.03227,-0.03147,-0.02034,-0.10598,-0.01068,-0.01622,0.06632,0.0465,0.02416,0.05338,0.02045,0.00628,-0.05949,-0.03908,0.02991,-0.02261,-0.04929,-0.02019,-0.07236,-0.0292,-0.10864,0.07149,0.01708,-0.01925,0.0237,0.08547,0.03108,-0.02142,0.00259,0.02001,-0.03796,0.01762,-0.05127,0.02106,-0.01438,0.0422,0.00378,0.01549,-0.04894,0.02527,0.064,0.02264,-0.0395,-0.00436,0.07988,-0.03398,0.03166,-0.06161,-0.07153,0.00859,0.00867,-0.01923,0.0685,-0.07939,-0.01391,-0.09174,0.02308,-0.02229,0.02927,-0.0475,-0.01661,0.00342,0.07022,0.04851,0.03677,-0.04286,-0.06689,-0.01704,-0.0191,0.02691,0.01093,-0.06337,0.01933,-0.04953,-0.04725,0.01383,-0.03197,0.00571,-0.02535,0.00509,-0.01408,-0.00554,0.0548,-0.06025,-0.00572,-0.03839,0.02243,0.0215,-0.05826,0.01218,0.01132,0.03301,-0.09342,-0.01815,0.05739,-0.01991,0.03059,-0.05599,0.02581,-0.03615,0.04324,0.00169,0.02299,0.0073,-0.00152,-0.00733,0.01711,-0.06285,0.11191,0.05951,-0.00261,-0.0044,0.04975,0.04295,-0.03679,0.03554,-0.02986,0.03652,-0.01652,0.01935,-0.00992,0.06162,-0.05302,-0.04776,0.06903,-0.07961,0.06229,-0.06738,0.04716,-0.01234,0.05584,-0.0802,-0.01144,-0.03914,0.00407,0.02477,-0.06555,0.04532,0.04099,0.07103,0.01821],"cohesion":{"mean":0.9317,"min":0.7819},"segments":[{"start":0,"end":10,"embedding":[-0.00361,0.05475,-0.07681,-0.03483,-0.01502,0.00412,-0.01411,-0.0231,-0.05551,-0.05265,-0.04983,0.03265,0.01804,-0.01472,0.01233,0.03718,-0.09336,0.03524,0.07358,0.08122,-0.0855,-0.05167,0.02816,-0.00453,-0.0408,-0.03002,0.06653,0.01153,-0.05017,-0.06328,0.04925,0.08922,0.01006,-0.00896,0.02245,0.01076,0.02206,-0.00731,0.10783,-0.00459,0.04561,0.05748,-0.02131,-0.00354,0.01808,0.02255,-0.00902,-0.06177,-0.05533,-0.00946,-0.06605,-0.04681,0.01307,-0.06394,-0.07306,0.03732,-0.00546,0.09851,0.07217,-0.00493,-0.04156,0.01797,-0.04263,-4e-05,-0.04717,-0.00765,0.06854,0.02336,-0.04776,-0.03509,-0.03924,0.01219,0.07535,0.00932,-0.00692,-0.03818,0.03392,-0.12408,-0.04247,-0.06981,-0.07907,-0.00248,-0.09134,-0.0068,0.02329,-0.00415,-0.00073,0.05324,-0.00029,-0.051,0.03221,0.0621,-0.03472,-0.0821,0.00965,-0.05734,-0.01978,-0.04131,-0.01623,-0.04722,-0.07601,0.05036,0.00712,0.01345,0.03644,-0.0116,-0.01551,-0.07679,0.01615,-0.04202,-0.03792,-0.05713,0.00928,0.02298,0.05178,-0.02267,-0.08968,0.0239,-0.07003,-0.02897,0.03512,0.0039,-0.00854,-0.01533,-0.13737,-0.0032,-0.06461,-0.01498,-0.06257,-0.01837,-0.03156,0.00258,0.06784,0.00519,0.0052,-0.08519,-0.03933,-0.00724,0.03771,-0.05703,0.02577,0.00055,0.00268,0.00446,0.05302,0.02571,-0.01061,-0.02129,0.00218,-0.03337,-0.03322,-0.03492,-0.04254,0.01736,0.03192,-0.08108,0.01716,-0.02426,0.03948,0.02872,-0.03409,0.01418,0.08656,-0.02004,-0.01181,-0.00859,-0.02483,-0.00573,-0.03835,-0.06307,0.00074,-0.06341,0.07556,0.00541,-0.02854,-0.03428,0.00946,-0.00791,-0.03738,0.00058,0.06574,-0.05789,0.03104,-0.05572,0.08255,-0.0152,0.02395,0.03605,-0.04155,-0.06639,-0.04393,-0.02334,-0.09723,0.10906,0.08987,0.03208,0.03988,0.03662,0.03594,-0.08261,0.0949,-0.07661,0.0682,0.01051,0.0225,0.01863,0.04884,-0.02745,0.00783,-0.00449,-0.0312,0.00404,-0.06245,0.02547,0.02269,-0.00501,-0.02921,0.00753,0.01421,-0.01131,0.04707,-0.04171,-0.08977,0.00796,0.01433,-0.04338,-0.00313,-0.05941,0.00168,-0.01221,-0.04029,-0.03616,0.07342,0.01146,-0.07301,0.00389,0.03016,-0.07283,-0.00893,0.02605,-0.00734,0.00656,-0.00704,-0.03396,-0.0131,-0.0027,0.01154,-0.06785,0.035,-0.014,0.00857,-0.00807,0.01236,0.03126,-0.05433,-0.02241,0.0363,0.07345,-0.06246,0.00383,-0.03393,0.05509,0.04442,0.06196,0.08141,0.03553,0.09225,0.07961,0.00971,-0.03029,0.02452,0.07836,-0.02655,0.01748,-0.04547,-0.02238,-0.04087,-0.06518,-0.05984,-0.03051,0.07194,-0.03276,-0.04072,0.02043,-0.03263,0.03335,0.00387,0.06242,-0.01662,0.01043,0.00801,0.10487,-0.0354,-0.01608,-0.01704,-0.05912,0.03849,-0.01861,0.03397,0.02732,-0.02894,0.08609,0.07198,0.00274,-0.06043,-0.01971,-0.02227,-0.0225,-0.03386,0.0117,-0.02293,-0.00893,0.01334,0.07825,-0.0397,0.02733,-0.04659,-0.05752,0.04834,0.01699,-0.01375,0.01161,-0.06935,0.00686,0.00871,-0.00227,-0.05515,0.00014,-0.03414,0.0486,-0.04303,-0.01145,0.02529,-0.01357,0.02756,0.01133,-0.01536,0.07678,-0.01691,0.09212,0.02039,0.02039,-0.00247,-0.03589,0.0011,0.00818,-0.04122,0.07009,0.01614,0.00612,-0.00312,-0.01713,-0.02278,-0.02094,0.05589,0.02825,0.00184,0.03134,-0.01574,0.01904,0.0639,0.01852,-0.09313,0.00999,0.0138,-0.0383,0.03683,0.01873,0.07593,-0.05018,0.02654,-0.04344,-0.03511,-0.04826,-0.09661,-0.0122,-0.01632,0.0737,0.05873,0.01794,0.04156,0.00849,0.03805,0.00713,-0.07673,0.03244,0.02366,-0.02235,-0.0176,-0.04169,-0.01617,-0.05481,0.05577,0.03337,-0.03722,0.0096,0.09882,0.02145,-0.00273,0.00867,0.05755,0.00663,0.03485,-0.00766,0.00194,0.00926,-0.00924,0.00018,0.01735,-0.02359,0.00281,0.04698,-0.0011,-0.01333,-0.00927,0.09297,-0.06052,0.03582,-0.02722,-0.03984,0.0003,-0.03412,-0.0187,0.05766,-0.06629,-0.00591,-0.09116,0.04265,0.04715,0.01171,-0.1,-0.02411,0.01512,0.00623,0.07129,0.00357,-0.03869,-0.05972,0.01588,-0.01033,0.03428,0.00715,-0.04891,0.01613,-0.0511,-0.0916,-0.01101,-0.03662,0.00021,-0.04079,-0.00786,0.01361,0.00465,0.00582,0.02753,0.00926,-0.04625,-0.00113,0.01821,-0.05611,0.0017,0.0544,0.00125,-0.1082,0.02827,0.02536,-0.03388,0.03672,-0.05476,-0.01492,-0.01341,0.04277,-0.01929,0.02697,0.01424,-0.03412,0.01171,-0.03103,-0.07196,0.09054,0.08242,-0.00302,0.03191,0.02711,-0.007,-0.03147,0.06755,-0.0535,-0.01164,0.00352,0.02642,0.03948,0.05565,-0.03293,-0.09679,0.08722,-0.00023,0.05376,-0.04802,0.06747,-0.01726,0.00599,-0.07409,-0.05113,-0.08365,0.02461,0.07831,-0.04458,0.02405,0.04413,0.06015,0.03703]},{"start":8,"end":18,"embedding":[-0.00943,0.06697,-0.06641,-0.03535,0.0094,0.00642,-0.01377,-0.01237,-0.05259,-0.05415,-0.04223,0.04528,0.01806,-0.01832,-0.00122,0.04986,-0.08807,0.02227,0.07338,0.08785,-0.09928,-0.02968,0.0365,0.0002,-0.05093,-0.0037,0.06927,0.00863,-0.04164,-0.06754,0.03981,0.09919,0.01198,-0.0022,0.02073,0.02001,0.03672,-0.02077,0.1303,-0.00549,0.03236,0.03725,-0.01084,-0.0106,0.01878,0.04297,-0.01017,-0.04894,-0.06516,-0.00483,-0.06162,-0.0413,0.01997,-0.06688,-0.09307,0.03285,0.01493,0.10346,0.08692,0.01585,-0.03551,-0.00996,-0.0365,-0.00402,-0.04047,-0.01423,0.07654,0.02547,-0.02021,-0.02386,-0.02907,-0.00499,0.07928,0.0172,-0.00038,-0.01906,0.02335,-0.12691,-0.03744,-0.06732,-0.07596,0.00661,-0.09612,-0.0044,-0.00562,-0.00014,0.00144,0.03651,0.01333,-0.06302,0.0225,0.076,-0.02686,-0.06529,0.00496,-0.05001,-0.01547,-0.03652,-0.02548,-0.03677,-0.07924,0.02218,0.00197,-0.00395,0.04584,-0.00375,-0.01709,-0.08095,0.01798,-0.0488,-0.03754,-0.04987,0.03007,0.01649,0.06508,-0.01801,-0.07408,0.03198,-0.06472,-0.03219,0.02056,-0.00128,-0.00584,-0.01928,-0.13959,-0.01189,-0.06191,-0.02079,-0.04576,-0.03209,-0.02767,0.01065,0.06389,-0.00188,0.00331,-0.07269,-0.0531,0.00439,0.01951,-0.06536,0.01642,3e-05,0.00167,0.00251,0.05082,0.02691,-0.01389,-0.00452,0.01237,-0.03029,-0.04109,-0.04942,-0.04075,0.00939,0.02986,-0.07295,0.01712,-0.02285,0.03914,0.02189,-0.02937,0.02996,0.08553,-0.0098,-0.02747,-0.00549,-0.021,-0.02105,-0.02968,-0.07148,-0.0139,-0.05541,0.0729,0.0267,-0.0199,-0.03417,0.00457,-0.01584,-0.03264,-0.00951,0.07189,-0.06114,0.04511,-0.05845,0.09163,-0.02524,0.02975,0.02641,-0.03635,-0.06921,-0.02854,-0.04373,-0.08731,0.10797,0.08722,0.03622,0.03323,0.01871,0.01236,-0.08603,0.09214,-0.07971,0.05985,-0.00046,0.02445,-0.00275,0.03637,-0.03473,0.00311,0.0063,-0.03466,0.0249,-0.05448,0.02728,0.04537,0.00054,-0.02418,0.0083,0.02286,-0.00149,0.04287,-0.0378,-0.08159,0.00396,-0.00317,-0.03241,0.02116,-0.06059,0.00658,-0.00413,-0.00246,-0.0347,0.07103,0.00146,-0.06473,0.02864,0.04162,-0.06408,-0.01254,0.01318,-0.00273,0.01493,-0.01604,-0.0326,-0.01602,0.00308,0.02532,-0.05639,0.02605,-0.0132,0.00651,-0.01401,0.00402,0.06561,-0.05575,-0.01712,0.03635,0.04825,-0.05711,0.00609,-0.03204,0.05919,0.04904,0.06139,0.069,0.02809,0.09929,0.06023,-0.01601,-0.0199,0.02156,0.08326,-0.02589,0.02868,-0.04156,-0.02721,-0.02578,-0.06675,-0.05764,-0.02443,0.07038,-0.02772,-0.02293,0.01395,-0.04457,0.00664,0.00993,0.0362,-0.0214,0.00173,0.00463,0.09632,-0.03497,-0.0181,-0.02691,-0.06706,0.03309,-0.02776,0.05976,0.02087,-0.03405,0.06999,0.0631,0.00435,-0.03933,-0.0289,-0.02758,-0.02454,-0.04227,0.04036,-0.03187,0.00613,0.01135,0.08701,-0.05589,0.02432,-0.02788,-0.05931,0.03523,0.00522,-0.00647,0.00322,-0.08517,-0.01089,0.00312,-0.01117,-0.06286,0.01031,-0.04743,0.04738,-0.03604,-0.01305,0.01016,-0.01196,0.04953,0.00835,-0.01219,0.0862,-0.02009,0.07864,0.03699,0.02783,0.00296,-0.02179,-0.01077,0.00788,-0.04864,0.05813,0.01937,0.02609,-0.00649,-0.0383,-0.02936,-0.01926,0.05554,0.0342,-0.00173,0.05696,0.00438,0.0165,0.05442,0.03541,-0.09122,0.00909,0.02216,-0.04297,0.04598,-0.00163,0.07524,-0.04455,0.01428,-0.03404,-0.02715,-0.0479,-0.10341,-0.02868,-0.02413,0.06583,0.06218,0.02068,0.05242,-0.00224,0.02881,-0.00127,-0.06579,0.01714,0.02666,-0.04315,-0.02221,-0.02854,-0.00432,-0.07111,0.05149,0.03996,-0.02324,0.00466,0.10946,0.02081,-0.00831,0.00611,0.04854,-0.00958,0.01691,-0.01824,0.01996,-0.00414,-0.00241,-0.0022,0.01979,-0.02401,0.0138,0.03453,0.00482,-0.00307,-0.01445,0.07458,-0.0404,0.02889,-0.03287,-0.0426,0.01463,-0.03766,-0.02563,0.06512,-0.07007,-0.00592,-0.09065,0.05128,0.0117,0.01681,-0.09596,-0.02417,0.01037,0.02201,0.07434,0.01009,-0.02683,-0.06881,0.00268,-0.0021,0.05683,0.0104,-0.05769,0.0009,-0.06475,-0.08671,-0.01181,-0.02938,-0.00875,-0.04816,-0.01598,0.00302,-0.00491,0.00815,0.02593,0.0099,-0.0419,-0.03097,0.04058,-0.04939,-0.00078,0.06746,0.01038,-0.11925,-0.01701,0.01643,-0.04627,0.03476,-0.06719,-0.00473,-0.01486,0.05102,-0.02657,0.03489,-0.00095,-0.03125,-0.00165,-0.02864,-0.0624,0.08863,0.09214,-0.01426,0.03745,0.04137,-0.01431,-0.03937,0.06097,-0.04226,0.01995,0.0021,0.04781,0.01327,0.05375,-0.05617,-0.0937,0.07133,-0.01824,0.06871,-0.04113,0.05003,-0.01511,-0.00037,-0.07913,-0.05511,-0.08844,0.02606,0.06668,-0.05015,0.0408,0.04031,0.05624,0.03503]}],"score_type":"cosine_similarity","tags":{"activities":[{"label":"romantic_evening","score":0.424,"support":0.741},{"label":"focus","score":0.4038,"support":0.481},{"label":"beach","score":0.3964,"support":0.407},{"label":"reading","score":0.3934,"support":0.296},{"label":"dancing","score":0.3932,"support":0.37}],"eras":[{"label":"2020s","score":0.4524,"support":0.778},{"label":"2000s","score":0.4473,"support":0.926},{"label":"retro","score":0.4422,"support":0.667},{"label":"2010s","score":0.4108,"support":0.185},{"label":"1980s","score":0.392,"support":0.222}],"genres":[{"label":"dance_pop","score":0.6093,"support":1},{"label":"electropop","score":0.5845,"support":0.741},{"label":"deep_house","score":0.5659,"support":0.407},{"label":"neo_soul","score":0.5656,"support":0.296},{"label":"j_pop","score":0.5563,"support":0.148}],"instruments":[{"label":"808","score":0.5025,"support":1},{"label":"hi_hats","score":0.335,"support":0.926},{"label":"drum_machine","score":0.3208,"support":0.963},{"label":"synth_bass","score":0.2508,"support":0},{"label":"kick_drum","score":0.2426,"support":0}],"moods":[{"label":"groovy","score":0.5084,"support":0.963},{"label":"sensual","score":0.4979,"support":0.926},{"label":"seductive","score":0.4923,"support":0.667},{"label":"happy","score":0.4836,"support":0.407},{"label":"atmospheric","score":0.4312,"support":0}],"vocals":[{"label":"backing_vocals","score":0.4601,"support":1},{"label":"vocoder","score":0.3409,"support":0.852},{"label":"lead_vocals","score":0.3268,"support":0.741},{"label":"vocal_chops","score":0.2852,"support":0.185},{"label":"rap","score":0.2827,"support":0.111}]},"warnings":[],"elapsed_ms":5180}`

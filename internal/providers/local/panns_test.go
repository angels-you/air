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
	"time"

	"github.com/angels-you/air/internal/audio"
	"github.com/angels-you/air/internal/embeddings"
	"github.com/angels-you/air/models"
	panns "github.com/angels-you/air/services/panns/client"
)

// pannsAnswer decodes the fixture.
func pannsAnswer(t *testing.T) *panns.Result {
	t.Helper()

	var r panns.Result
	if err := json.Unmarshal([]byte(pannsFixture), &r); err != nil {
		t.Fatal(err)
	}

	return &r
}

// pannsLabels are the labels of a tag list of Data.
func pannsLabels(t *testing.T, v any) []string {
	t.Helper()

	list, _ := v.([]any)
	var out []string
	for _, item := range list {
		m, _ := item.(map[string]any)
		label, _ := m["label"].(string)
		score, ok1 := m["score"].(float64)
		peak, ok2 := m["max"].(float64)
		if label == "" || !ok1 || !ok2 || peak < score-0.00002 {
			t.Fatalf("bad tag %v", item)
		}
		if score < pannsMinMean && peak < pannsMinMax {
			t.Fatalf("tag %v is below both limits", item)
		}
		out = append(out, label)
	}

	return out
}

// has reports s in list.
func pannsHas(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}

	return false
}

func TestPANNsBuckets(t *testing.T) {
	r := pannsAnswer(t)
	if len(r.Classes.Labels) != 527 {
		t.Fatalf("%d classes in the fixture", len(r.Classes.Labels))
	}

	known := map[string]bool{}
	for _, label := range r.Classes.Labels {
		known[label] = true
	}

	// every label of the table is a class of the model, in one bucket only
	seen := map[string]string{}
	total := 0
	for bucket, labels := range pannsBuckets {
		for _, label := range labels {
			total++
			if !known[label] {
				t.Errorf("%s: %q is not an AudioSet class of the model", bucket, label)
			}
			if other, ok := seen[label]; ok {
				t.Errorf("%q is in %s and %s", label, other, bucket)
			}
			seen[label] = bucket
		}
	}

	if total != 79+49+7+28 || len(pannsBuckets["moods"]) != 7 {
		t.Errorf("%d labels in the table", total)
	}

	for label := range pannsFeatures {
		if !known[label] {
			t.Errorf("feature class %q is not a class of the model", label)
		}
	}
}

func TestPANNsOutput(t *testing.T) {
	r := pannsAnswer(t)
	out, err := pannsOutput(r)
	if err != nil {
		t.Fatal(err)
	}

	if out.Model != "Cnn14_mAP=0.431" || out.Version != "0dc499e40e97" || out.Partial || len(out.Warnings) != 0 {
		t.Fatalf("model %q version %q partial %v warnings %v", out.Model, out.Version, out.Partial, out.Warnings)
	}
	if out.AudioSeconds == nil || *out.AudioSeconds != r.Duration {
		t.Fatalf("audio seconds %v", out.AudioSeconds)
	}
	if out.Data["score_type"] != "sigmoid" || out.Data["windows"] != r.WindowCount || out.Data["classes"] != 527 {
		t.Fatalf("data %v", out.Data)
	}

	// the buckets hold only their own labels, sorted by the mean score
	for _, bucket := range []string{"instruments", "genres", "moods", "vocals", "tags"} {
		labels := pannsLabels(t, out.Data[bucket])
		if len(labels) == 0 || len(labels) > pannsBucketMax {
			t.Errorf("%s: %d labels", bucket, len(labels))
		}

		last := 2.0
		for i, label := range labels {
			want := pannsBucket[label]
			if want == "" {
				want = "tags"
			}
			if want != bucket {
				t.Errorf("%q is in %s, want %s", label, bucket, want)
			}

			score := out.Data[bucket].([]any)[i].(map[string]any)["score"].(float64)
			if score > last {
				t.Errorf("%s is not sorted at %q", bucket, label)
			}
			last = score
		}
	}

	// the fixture is a song with a sung voice
	want := map[string][]string{
		"genres":      {"Rhythm and blues", "Funk", "Soul music", "Pop music"},
		"instruments": {"Musical instrument", "Drum machine", "Guitar"},
		"moods":       {"Happy music", "Exciting music", "Tender music"},
		"vocals":      {"Singing", "Speech"},
		"tags":        {"Music", "Zing"},
	}
	for bucket, labels := range want {
		got := pannsLabels(t, out.Data[bucket])
		if len(got) < len(labels) || strings.Join(got[:len(labels)], "|") != strings.Join(labels, "|") {
			t.Errorf("%s = %v, want %v first", bucket, got, labels)
		}
	}

	// below the limits of their bucket: a quiet vocal class and noise outside music
	if pannsHas(pannsLabels(t, out.Data["vocals"]), "Rapping") || pannsHas(pannsLabels(t, out.Data["tags"]), "Vehicle") {
		t.Errorf("vocals %v tags %v", out.Data["vocals"], out.Data["tags"])
	}

	// features
	f := out.Features
	for _, k := range []string{"music_mean", "music_max", "speech_mean", "speech_max", "singing_mean", "singing_max", "singing_windows_ratio"} {
		v, ok := f[k].(float64)
		if !ok || v < 0 || v > 1 {
			t.Errorf("feature %s = %v", k, f[k])
		}
	}
	if f["music_mean"] != 0.79916 || f["singing_mean"] != 0.09198 || f["singing_max"] != 0.13578 || f["speech_mean"] != 0.05888 || f["singing_windows_ratio"] != 1.0 || f["singing_windows_threshold"] != pannsSinging || f["score_type"] != "sigmoid" {
		t.Errorf("features %v", f)
	}
	top, _ := f["top_tags"].([]any)
	if len(top) != pannsTopTags || top[0].(map[string]any)["label"] != "Music" {
		t.Errorf("top tags %v", top)
	}

	// the timeline: one value per window
	line, _ := out.Data["timeline"].(map[string]any)
	for _, k := range []string{"music", "speech", "singing"} {
		if steps, _ := line[k].([]any); len(steps) != r.WindowCount {
			t.Errorf("timeline %s: %d steps, %d windows", k, len(steps), r.WindowCount)
		}
	}
	if line["step_seconds"] != 10.0 || line["start"] != 0.0 || line["end"] != r.Duration {
		t.Errorf("timeline %v", line)
	}

	// the embedding: normalized copy, the answer is not touched
	if len(out.Embeddings) != 1 {
		t.Fatalf("%d embeddings", len(out.Embeddings))
	}
	e := out.Embeddings[0]
	if e.Type != models.EmbeddingAudio || e.Model != "Cnn14_mAP=0.431" || e.Version != out.Version || e.Dimensions != len(r.Embedding) || e.Aggregation != "mean_pooling" || e.Segments != r.WindowCount {
		t.Fatalf("embedding %+v", e)
	}
	if e.Normalized == nil || !*e.Normalized || !embeddings.IsNormalized(e.Vector) || embeddings.IsNormalized(r.Embedding) {
		t.Fatalf("embedding norm %v, answer norm %v", embeddings.Norm(e.Vector), embeddings.Norm(r.Embedding))
	}

	// the typed tags of parse carry the score type
	res := &models.ProviderResult{}
	parse(res, out, "panns", "sha", 0)
	tags := res.Out.Tags
	if tags == nil || len(tags.Genres) == 0 || len(tags.Instruments) == 0 || len(tags.Vocals) == 0 || len(tags.Moods) == 0 || len(tags.Other) == 0 {
		t.Fatalf("tags %+v", tags)
	}
	if g := tags.Genres[0]; g.ScoreType != "sigmoid" || g.Score == nil || *g.Score <= 0 {
		t.Fatalf("genre %+v", g)
	}
	if len(res.Out.Embeddings) != 1 || res.Out.Embeddings[0].Provider != "panns" || res.Out.Embeddings[0].SourceHash != "sha" {
		t.Fatalf("embeddings %+v", res.Out.Embeddings)
	}
}

func TestPANNsOutputBad(t *testing.T) {

	// columns of different length are a bad response
	r := pannsAnswer(t)
	r.Classes.Max = r.Classes.Max[:10]
	_, err := pannsOutput(r)
	var perr *models.ProviderError
	if !errors.As(err, &perr) || perr.Code != models.CodeBadResponse {
		t.Fatalf("err %v", err)
	}

	// no classes at all too, never an empty success
	if _, err = pannsOutput(&panns.Result{Model: "x"}); !errors.As(err, &perr) || perr.Code != models.CodeBadResponse {
		t.Fatalf("err %v", err)
	}

	// a score outside 0..1
	r = pannsAnswer(t)
	r.Classes.Mean[3] = 1.5
	if _, err = pannsOutput(r); !errors.As(err, &perr) || perr.Code != models.CodeBadResponse {
		t.Fatalf("err %v", err)
	}

	// an embedding that is not finite is dropped with a warning
	r = pannsAnswer(t)
	r.Embedding[1] = float32(math.NaN())
	out, err := pannsOutput(r)
	if err != nil || !out.Partial || len(out.Embeddings) != 0 || len(out.Warnings) != 1 || len(pannsLabels(t, out.Data["genres"])) == 0 {
		t.Fatalf("out %+v err %v", out, err)
	}

	// a vector of another length than declared too
	r = pannsAnswer(t)
	r.EmbeddingDim = 2048
	if out, err = pannsOutput(r); err != nil || !out.Partial || len(out.Embeddings) != 0 {
		t.Fatalf("out %+v err %v", out, err)
	}

	// no embedding in the answer
	r = pannsAnswer(t)
	r.Embedding = nil
	if out, err = pannsOutput(r); err != nil || !out.Partial || len(out.Embeddings) != 0 {
		t.Fatalf("out %+v err %v", out, err)
	}

	// a long track: the timeline is merged to at most 100 steps
	r = pannsAnswer(t)
	n := 250
	r.Timeline = panns.Timeline{Scores: map[string][]float64{}}
	for i := 0; i < n; i++ {
		r.Timeline.Starts = append(r.Timeline.Starts, float64(i*10))
		r.Timeline.Ends = append(r.Timeline.Ends, float64(i*10+10))
		for label := range pannsFeatures {
			r.Timeline.Scores[label] = append(r.Timeline.Scores[label], float64(i%2)*0.1)
		}
	}
	out, err = pannsOutput(r)
	if err != nil {
		t.Fatal(err)
	}
	line := out.Data["timeline"].(map[string]any)
	if steps := line["singing"].([]any); len(steps) != 84 || line["step_seconds"] != 30.0 || out.Features["singing_windows_ratio"] != 0.5 {
		t.Fatalf("%d steps of %v s, ratio %v", len(steps), line["step_seconds"], out.Features["singing_windows_ratio"])
	}
}

func TestPANNsService(t *testing.T) {
	mode := "ok"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer secret" {
			t.Errorf("no api key on %s", r.URL.Path)
		}

		switch {
		case r.URL.Path == "/readyz" && mode == "loading":
			w.WriteHeader(http.StatusServiceUnavailable)
			io.WriteString(w, `{"detail":"Model is not ready"}`)
		case r.URL.Path == "/readyz":
			io.WriteString(w, `{"status":"ready","model":"Cnn14_mAP=0.431"}`)
		case r.URL.Path != "/v1/analyze" || r.Method != http.MethodPost:
			http.NotFound(w, r)
		case mode == "invalid":
			w.WriteHeader(http.StatusUnprocessableEntity)
			io.WriteString(w, `{"detail":"Audio cannot be decoded or decode timed out"}`)
		case mode == "busy":
			w.WriteHeader(http.StatusTooManyRequests)
			io.WriteString(w, `{"detail":"Model busy"}`)
		case mode == "broken":
			w.WriteHeader(http.StatusInternalServerError)
			io.WriteString(w, `Internal Server Error`)
		case mode == "garbage":
			io.WriteString(w, `{"model":"Cnn14_mAP=0.431","classes":{}}`)
		default:
			body, _ := io.ReadAll(r.Body)
			if string(body) != "RIFF" || r.URL.Query().Get("embedding") != "true" {
				t.Errorf("body %q query %s", body, r.URL.RawQuery)
			}
			io.WriteString(w, pannsFixture)
		}
	}))
	defer srv.Close()

	path := filepath.Join(t.TempDir(), "audio_32000_mono.wav")
	if err := os.WriteFile(path, []byte("RIFF"), 0o600); err != nil {
		t.Fatal(err)
	}

	a := NewPANNs(ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "secret", Timeout: 10 * time.Second})
	if a.Name() != "panns" || a.spec.Name() != audio.WAV32Mono.Name() || a.Check() != nil {
		t.Fatalf("service %s %+v", a.Name(), a.spec)
	}

	ctx := context.Background()
	f := &audio.File{Path: path, Spec: a.spec, Duration: 4}

	// ready and a full answer
	if err := a.ping(ctx); err != nil {
		t.Fatal(err)
	}
	out, err := a.run(ctx, nil, f)
	if err != nil || len(out.Embeddings) != 1 || !pannsHas(pannsLabels(t, out.Data["tags"]), "Music") {
		t.Fatalf("out %+v err %v", out, err)
	}

	// the errors of the service
	for m, code := range map[string]string{
		"invalid": models.CodeInvalidAudio,
		"busy":    models.CodeRateLimited,
		"broken":  models.CodeInternal,
		"garbage": models.CodeBadResponse,
	} {
		mode = m
		_, err = a.run(ctx, nil, f)
		var perr *models.ProviderError
		if !errors.As(err, &perr) || perr.Code != code {
			t.Errorf("%s: err %v, want %s", m, err, code)
		}
	}

	// the model is still loading: the provider is unavailable
	mode = "loading"
	err = a.ping(ctx)
	var perr *models.ProviderError
	if !errors.As(err, &perr) || perr.Code != models.CodeModelUnavailable || !strings.Contains(perr.Message, "Model is not ready") {
		t.Fatalf("ping err %v", err)
	}

	// the container is gone: a transport error, retryable
	srv.Close()
	if err = a.ping(ctx); !errors.As(err, &perr) || perr.Code != models.CodeProviderUnavailable {
		t.Fatalf("ping err %v", err)
	}

	// a cancelled job is not a provider error
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err = a.run(cctx, nil, f); !errors.Is(err, context.Canceled) {
		t.Fatalf("run err %v", err)
	}
}

// pannsFixture is a real answer of the service (services/panns, checkpoint
// Cnn14_mAP=0.431.pth) for a 213 s song with a sung voice, as the Go
// client got it, with all 527 classes; only the embedding is cut to its
// first 16 of 2048 values (embedding_dim follows), the tags to 5 and the
// segments are left out.
const pannsFixture = `{"model":"Cnn14_mAP=0.431","version":"0dc499e40e97","packages":{"panns_inference":"0.1.1","torch":"2.7.1"},"device":"cpu","sample_rate":32000,"duration":213.333,
"window_seconds":10,"window_count":22,"aggregation":"duration_weighted_mean","score_type":"sigmoid","tags":[{"index":137,"id":"/m/04rlf","label":"Music",
"score":0.79916,"max":0.83848},{"index":226,"id":"/m/06j6l","label":"Rhythm and blues","score":0.28153,"max":0.49869},{"index":232,"id":"/m/02x8m",
"label":"Funk","score":0.15227,"max":0.33719},{"index":227,"id":"/m/0gywn","label":"Soul music","score":0.13583,"max":0.3188},{"index":216,"id":"/m/064t9",
"label":"Pop music","score":0.11922,"max":0.20217}],"classes":{"ids":["/m/09x0r","/m/05zppz","/m/02zsn","/m/0ytgt","/m/01h8n0","/m/02qldy","/m/0261r1",
"/m/0brhx","/m/07p6fty","/m/07q4ntr","/m/07rwj3x","/m/07sr1lc","/m/04gy_2","/t/dd00135","/m/03qc9zr","/m/02rtxlg","/m/01j3sz","/t/dd00001","/m/07r660_",
"/m/07s04w4","/m/07sq110","/m/07rgt08","/m/0463cq4","/t/dd00002","/m/07qz6j3","/m/07qw_06","/m/07plz5l","/m/015lz1","/m/0l14jd","/m/01swy6","/m/02bk07",
"/m/01c194","/t/dd00003","/t/dd00004","/t/dd00005","/t/dd00006","/m/06bxc","/m/02fxyj","/m/07s2xch","/m/07r4k75","/m/01w250","/m/0lyf6","/m/07mzm6","/m/01d3sd",
"/m/07s0dtb","/m/07pyy8b","/m/07q0yl5","/m/01b_21","/m/0dl9sf8","/m/01hsr_","/m/07ppn3j","/m/06h7j","/m/07qv_x_","/m/07pbtc8","/m/03cczk","/m/07pdhp0",
"/m/0939n_","/m/01g90h","/m/03q5_w","/m/02p3nc","/m/02_nn","/m/0k65p","/m/025_jnm","/m/0l15bq","/m/01jg02","/m/01jg1z","/m/053hz1","/m/028ght","/m/07rkbfh",
"/m/03qtwd","/m/07qfr4h","/t/dd00013","/m/0jbk","/m/068hy","/m/0bt9lr","/m/05tny_","/m/07r_k2n","/m/07qf0zm","/m/07rc7d9","/m/0ghcn6","/t/dd00136","/m/01yrx",
"/m/02yds9","/m/07qrkrw","/m/07rjwbb","/m/07r81j2","/m/0ch8v","/m/03k3r","/m/07rv9rh","/m/07q5rw0","/m/01xq0k1","/m/07rpkh9","/m/0239kh","/m/068zj","/t/dd00018",
"/m/03fwl","/m/07q0h5t","/m/07bgp","/m/025rv6n","/m/09b5t","/m/07st89h","/m/07qn5dc","/m/01rd7k","/m/07svc2k","/m/09ddx","/m/07qdb04","/m/0dbvp","/m/07qwf61",
"/m/01280g","/m/0cdnk","/m/04cvmfc","/m/015p6","/m/020bb7","/m/07pggtn","/m/07sx8x_","/m/0h0rv","/m/07r_25d","/m/04s8yn","/m/07r5c2p","/m/09d5_","/m/07r_80w",
"/m/05_wcq","/m/01z5f","/m/06hps","/m/04rmv","/m/07r4gkf","/m/03vt0","/m/09xqv","/m/09f96","/m/0h2mp","/m/07pjwq1","/m/01h3n","/m/09ld4","/m/07st88b","/m/078jl",
"/m/07qn4z3","/m/032n05","/m/04rlf","/m/04szw","/m/0fx80y","/m/0342h","/m/02sgy","/m/018vs","/m/042v_gx","/m/06w87","/m/01glhc","/m/07s0s5r","/m/018j2",
"/m/0jtg0","/m/04rzd","/m/01bns_","/m/07xzm","/m/05148p4","/m/05r5c","/m/01s0ps","/m/013y1f","/m/03xq_f","/m/03gvt","/m/0l14qv","/m/01v1d8","/m/03q5t",
"/m/0l14md","/m/02hnl","/m/0cfdd","/m/026t6","/m/06rvn","/m/03t3fj","/m/02k_mr","/m/0bm02","/m/011k_j","/m/01p970","/m/01qbl","/m/03qtq","/m/01sm1g","/m/07brj",
"/m/05r5wn","/m/0xzly","/m/0mbct","/m/016622","/m/0j45pbj","/m/0dwsp","/m/0dwtp","/m/0dwt5","/m/0l156b","/m/05pd6","/m/01kcd","/m/0319l","/m/07gql","/m/07c6l",
"/m/0l14_3","/m/02qmj0d","/m/07y_7","/m/0d8_n","/m/01xqw","/m/02fsn","/m/085jw","/m/0l14j_","/m/06ncr","/m/01wy6","/m/03m5k","/m/0395lw","/m/03w41f",
"/m/027m70_","/m/0gy1t2s","/m/07n_g","/m/0f8s22","/m/026fgl","/m/0150b9","/m/03qjg","/m/0mkg","/m/0192l","/m/02bxd","/m/0l14l2","/m/07kc_","/m/0l14t7",
"/m/01hgjl","/m/064t9","/m/0glt670","/m/02cz_7","/m/06by7","/m/03lty","/m/05r6t","/m/0dls3","/m/0dl5d","/m/07sbbz2","/m/05w3f","/m/06j6l","/m/0gywn","/m/06cqb",
"/m/01lyv","/m/015y_n","/m/0gg8l","/m/02x8m","/m/02w4v","/m/06j64v","/m/03_d0","/m/026z9","/m/0ggq0m","/m/05lls","/m/02lkt","/m/03mb9","/m/07gxw","/m/07s72n",
"/m/0283d","/m/0m0jc","/m/08cyft","/m/0fd3y","/m/07lnk","/m/0g293","/m/0ln16","/m/0326g","/m/0155w","/m/05fw6t","/m/02v2lh","/m/0y4f8","/m/0z9c","/m/0164x2",
"/m/0145m","/m/02mscn","/m/016cjb","/m/028sqc","/m/015vgc","/m/0dq0md","/m/06rqw","/m/02p0sh1","/m/05rwpb","/m/074ft","/m/025td0t","/m/02cjck","/m/03r5q_",
"/m/0l14gg","/m/07pkxdp","/m/01z7dr","/m/0140xf","/m/0ggx5q","/m/04wptg","/t/dd00031","/t/dd00032","/t/dd00033","/t/dd00034","/t/dd00035","/t/dd00036",
"/t/dd00037","/m/03m9d0z","/m/09t49","/t/dd00092","/m/0jb2l","/m/0ngt1","/m/0838f","/m/06mb1","/m/07r10fb","/t/dd00038","/m/0j6m2","/m/0j2kx","/m/05kq4",
"/m/034srq","/m/06wzb","/m/07swgks","/m/02_41","/m/07pzfmf","/m/07yv9","/m/019jd","/m/0hsrw","/m/056ks2","/m/02rlv9","/m/06q74","/m/012f08","/m/0k4j",
"/m/0912c9","/m/07qv_d5","/m/02mfyn","/m/04gxbd","/m/07rknqz","/m/0h9mv","/t/dd00134","/m/0ltv","/m/07r04","/m/0gvgw0","/m/05x_td","/m/02rhddq","/m/03cl9h",
"/m/01bjv","/m/03j1ly","/m/04qvtq","/m/012n7d","/m/012ndj","/m/04_sv","/m/0btp2","/m/06d_3","/m/07jdr","/m/04zmvq","/m/0284vy3","/m/01g50p","/t/dd00048",
"/m/0195fx","/m/0k5j","/m/014yck","/m/04229","/m/02l6bg","/m/09ct_","/m/0cmf2","/m/0199g","/m/06_fw","/m/02mk9","/t/dd00065","/m/08j51y","/m/01yg9g","/m/01j4z9",
"/t/dd00066","/t/dd00067","/m/01h82_","/t/dd00130","/m/07pb8fc","/m/07q2z82","/m/02dgv","/m/03wwcy","/m/07r67yg","/m/02y_763","/m/07rjzl8","/m/07r4wb8",
"/m/07qcpgn","/m/07q6cd_","/m/0642b4","/m/0fqfqc","/m/04brg2","/m/023pjk","/m/07pn_8q","/m/0dxrf","/m/0fx9l","/m/02pjr4","/m/02jz0l","/m/0130jx","/m/03dnzn",
"/m/03wvsk","/m/01jt3m","/m/012xff","/m/04fgwm","/m/0d31p","/m/01s0vc","/m/03v3yw","/m/0242l","/m/01lsmm","/m/02g901","/m/05rj2","/m/0316dw","/m/0c2wf",
"/m/01m2v","/m/081rb","/m/07pp_mv","/m/07cx4","/m/07pp8cl","/m/01hnzm","/m/02c8p","/m/015jpf","/m/01z47d","/m/046dlr","/m/03kmc9","/m/0dgbq","/m/030rvx",
"/m/01y3hg","/m/0c3f7m","/m/04fq5q","/m/0l156k","/m/06hck5","/t/dd00077","/m/02bm9n","/m/01x3z","/m/07qjznt","/m/07qjznl","/m/0l7xg","/m/05zc1","/m/0llzx",
"/m/02x984l","/m/025wky1","/m/024dl","/m/01m4t","/m/0dv5r","/m/07bjf","/m/07k1x","/m/03l9g","/m/03p19w","/m/01b82r","/m/02p01q","/m/023vsd","/m/0_ksk",
"/m/01d380","/m/014zdl","/m/032s66","/m/04zjc","/m/02z32qm","/m/0_1c","/m/073cg4","/m/0g6b5","/g/122z_qxw","/m/07qsvvw","/m/07pxg6y","/m/07qqyl4","/m/083vt",
"/m/07pczhz","/m/07pl1bw","/m/07qs1cx","/m/039jq","/m/07q7njn","/m/07rn7sz","/m/04k94","/m/07rrlb6","/m/07p6mqd","/m/07qlwh6","/m/07r5v4s","/m/07prgkl",
"/m/07pqc89","/t/dd00088","/m/07p7b8y","/m/07qlf79","/m/07ptzwd","/m/07ptfmf","/m/0dv3j","/m/0790c","/m/0dl83","/m/07rqsjt","/m/07qnq_y","/m/07rrh0c",
"/m/0b_fwt","/m/02rr_","/m/07m2kt","/m/018w8","/m/07pws3f","/m/07ryjzk","/m/07rdhzs","/m/07pjjrj","/m/07pc8lb","/m/07pqn27","/m/07rbp7_","/m/07pyf11",
"/m/07qb_dv","/m/07qv4k0","/m/07pdjhy","/m/07s8j8t","/m/07plct2","/t/dd00112","/m/07qcx4z","/m/02fs_r","/m/07qwdck","/m/07phxs1","/m/07rv4dm","/m/07s02z0",
"/m/07qh7jl","/m/07qwyj0","/m/07s34ls","/m/07qmpdm","/m/07p9k1k","/m/07qc9xj","/m/07rwm0c","/m/07phhsh","/m/07qyrcz","/m/07qfgpx","/m/07rcgpl","/m/07p78v5",
"/t/dd00121","/m/07s12q4","/m/028v0c","/m/01v_m0","/m/0b9m1","/m/0hdsk","/m/0c1dj","/m/07pt_g0","/t/dd00125","/t/dd00126","/t/dd00127","/t/dd00128","/t/dd00129",
"/m/01b9nn","/m/01jnbd","/m/096m7z","/m/06_y0by","/m/07rgkc5","/m/06xkwv","/m/0g12c5","/m/08p9q4","/m/07szfh9","/m/0chx_","/m/0cj0r","/m/07p_0gm","/m/01jwx6",
"/m/07c52","/m/06bz3","/m/07hvw1"],"labels":["Speech","Male speech, man speaking","Female speech, woman speaking","Child speech, kid speaking","Conversation",
"Narration, monologue","Babbling","Speech synthesizer","Shout","Bellow","Whoop","Yell","Battle cry","Children shouting","Screaming","Whispering","Laughter",
"Baby laughter","Giggle","Snicker","Belly laugh","Chuckle, chortle","Crying, sobbing","Baby cry, infant cry","Whimper","Wail, moan","Sigh","Singing","Choir",
"Yodeling","Chant","Mantra","Male singing","Female singing","Child singing","Synthetic singing","Rapping","Humming","Groan","Grunt","Whistling","Breathing",
"Wheeze","Snoring","Gasp","Pant","Snort","Cough","Throat clearing","Sneeze","Sniff","Run","Shuffle","Walk, footsteps","Chewing, mastication","Biting","Gargling",
"Stomach rumble","Burping, eructation","Hiccup","Fart","Hands","Finger snapping","Clapping","Heart sounds, heartbeat","Heart murmur","Cheering","Applause",
"Chatter","Crowd","Hubbub, speech noise, speech babble","Children playing","Animal","Domestic animals, pets","Dog","Bark","Yip","Howl","Bow-wow","Growling",
"Whimper (dog)","Cat","Purr","Meow","Hiss","Caterwaul","Livestock, farm animals, working animals","Horse","Clip-clop","Neigh, whinny","Cattle, bovinae","Moo",
"Cowbell","Pig","Oink","Goat","Bleat","Sheep","Fowl","Chicken, rooster","Cluck","Crowing, cock-a-doodle-doo","Turkey","Gobble","Duck","Quack","Goose","Honk",
"Wild animals","Roaring cats (lions, tigers)","Roar","Bird","Bird vocalization, bird call, bird song","Chirp, tweet","Squawk","Pigeon, dove","Coo","Crow","Caw",
"Owl","Hoot","Bird flight, flapping wings","Canidae, dogs, wolves","Rodents, rats, mice","Mouse","Patter","Insect","Cricket","Mosquito","Fly, housefly","Buzz",
"Bee, wasp, etc.","Frog","Croak","Snake","Rattle","Whale vocalization","Music","Musical instrument","Plucked string instrument","Guitar","Electric guitar",
"Bass guitar","Acoustic guitar","Steel guitar, slide guitar","Tapping (guitar technique)","Strum","Banjo","Sitar","Mandolin","Zither","Ukulele",
"Keyboard (musical)","Piano","Electric piano","Organ","Electronic organ","Hammond organ","Synthesizer","Sampler","Harpsichord","Percussion","Drum kit",
"Drum machine","Drum","Snare drum","Rimshot","Drum roll","Bass drum","Timpani","Tabla","Cymbal","Hi-hat","Wood block","Tambourine","Rattle (instrument)",
"Maraca","Gong","Tubular bells","Mallet percussion","Marimba, xylophone","Glockenspiel","Vibraphone","Steelpan","Orchestra","Brass instrument","French horn",
"Trumpet","Trombone","Bowed string instrument","String section","Violin, fiddle","Pizzicato","Cello","Double bass","Wind instrument, woodwind instrument",
"Flute","Saxophone","Clarinet","Harp","Bell","Church bell","Jingle bell","Bicycle bell","Tuning fork","Chime","Wind chime","Change ringing (campanology)",
"Harmonica","Accordion","Bagpipes","Didgeridoo","Shofar","Theremin","Singing bowl","Scratching (performance technique)","Pop music","Hip hop music","Beatboxing",
"Rock music","Heavy metal","Punk rock","Grunge","Progressive rock","Rock and roll","Psychedelic rock","Rhythm and blues","Soul music","Reggae","Country",
"Swing music","Bluegrass","Funk","Folk music","Middle Eastern music","Jazz","Disco","Classical music","Opera","Electronic music","House music","Techno",
"Dubstep","Drum and bass","Electronica","Electronic dance music","Ambient music","Trance music","Music of Latin America","Salsa music","Flamenco","Blues",
"Music for children","New-age music","Vocal music","A capella","Music of Africa","Afrobeat","Christian music","Gospel music","Music of Asia","Carnatic music",
"Music of Bollywood","Ska","Traditional music","Independent music","Song","Background music","Theme music","Jingle (music)","Soundtrack music","Lullaby",
"Video game music","Christmas music","Dance music","Wedding music","Happy music","Funny music","Sad music","Tender music","Exciting music","Angry music",
"Scary music","Wind","Rustling leaves","Wind noise (microphone)","Thunderstorm","Thunder","Water","Rain","Raindrop","Rain on surface","Stream","Waterfall",
"Ocean","Waves, surf","Steam","Gurgling","Fire","Crackle","Vehicle","Boat, Water vehicle","Sailboat, sailing ship","Rowboat, canoe, kayak",
"Motorboat, speedboat","Ship","Motor vehicle (road)","Car","Vehicle horn, car horn, honking","Toot","Car alarm","Power windows, electric windows","Skidding",
"Tire squeal","Car passing by","Race car, auto racing","Truck","Air brake","Air horn, truck horn","Reversing beeps","Ice cream truck, ice cream van","Bus",
"Emergency vehicle","Police car (siren)","Ambulance (siren)","Fire engine, fire truck (siren)","Motorcycle","Traffic noise, roadway noise","Rail transport",
"Train","Train whistle","Train horn","Railroad car, train wagon","Train wheels squealing","Subway, metro, underground","Aircraft","Aircraft engine","Jet engine",
"Propeller, airscrew","Helicopter","Fixed-wing aircraft, airplane","Bicycle","Skateboard","Engine","Light engine (high frequency)",
"Dental drill, dentist's drill","Lawn mower","Chainsaw","Medium engine (mid frequency)","Heavy engine (low frequency)","Engine knocking","Engine starting",
"Idling","Accelerating, revving, vroom","Door","Doorbell","Ding-dong","Sliding door","Slam","Knock","Tap","Squeak","Cupboard open or close",
"Drawer open or close","Dishes, pots, and pans","Cutlery, silverware","Chopping (food)","Frying (food)","Microwave oven","Blender","Water tap, faucet",
"Sink (filling or washing)","Bathtub (filling or washing)","Hair dryer","Toilet flush","Toothbrush","Electric toothbrush","Vacuum cleaner","Zipper (clothing)",
"Keys jangling","Coin (dropping)","Scissors","Electric shaver, electric razor","Shuffling cards","Typing","Typewriter","Computer keyboard","Writing","Alarm",
"Telephone","Telephone bell ringing","Ringtone","Telephone dialing, DTMF","Dial tone","Busy signal","Alarm clock","Siren","Civil defense siren","Buzzer",
"Smoke detector, smoke alarm","Fire alarm","Foghorn","Whistle","Steam whistle","Mechanisms","Ratchet, pawl","Clock","Tick","Tick-tock","Gears","Pulleys",
"Sewing machine","Mechanical fan","Air conditioning","Cash register","Printer","Camera","Single-lens reflex camera","Tools","Hammer","Jackhammer","Sawing",
"Filing (rasp)","Sanding","Power tool","Drill","Explosion","Gunshot, gunfire","Machine gun","Fusillade","Artillery fire","Cap gun","Fireworks","Firecracker",
"Burst, pop","Eruption","Boom","Wood","Chop","Splinter","Crack","Glass","Chink, clink","Shatter","Liquid","Splash, splatter","Slosh","Squish","Drip","Pour",
"Trickle, dribble","Gush","Fill (with liquid)","Spray","Pump (liquid)","Stir","Boiling","Sonar","Arrow","Whoosh, swoosh, swish","Thump, thud","Thunk",
"Electronic tuner","Effects unit","Chorus effect","Basketball bounce","Bang","Slap, smack","Whack, thwack","Smash, crash","Breaking","Bouncing","Whip","Flap",
"Scratch","Scrape","Rub","Roll","Crushing","Crumpling, crinkling","Tearing","Beep, bleep","Ping","Ding","Clang","Squeal","Creak","Rustle","Whir","Clatter",
"Sizzle","Clicking","Clickety-clack","Rumble","Plop","Jingle, tinkle","Hum","Zing","Boing","Crunch","Silence","Sine wave","Harmonic","Chirp tone","Sound effect",
"Pulse","Inside, small room","Inside, large room or hall","Inside, public space","Outside, urban or manmade","Outside, rural or natural","Reverberation","Echo",
"Noise","Environmental noise","Static","Mains hum","Distortion","Sidetone","Cacophony","White noise","Pink noise","Throbbing","Vibration","Television","Radio",
"Field recording"],"mean":[0.05888,0.00095,0.00267,0.00118,0.00035,0.00095,8e-05,0.00049,0.0004,0.00064,0.0007,0.00024,0.0001,0.0001,0.00025,0.00023,0.0002,
8e-05,7e-05,0.00011,6e-05,0.00016,0.0001,0.0001,0.00016,0.0001,0.00054,0.09198,0.00276,0.00058,0.00045,0.00047,0.00304,0.00677,0.00075,0.00083,0.01721,0.00245,
0.00048,0.00015,0.00035,0.00035,6e-05,0.00015,0.00035,5e-05,0.00054,0.00029,0.00039,0.00033,6e-05,0.00032,0.00019,0.00023,0.0001,0.00018,0.00014,8e-05,0.00014,
0.0001,0.00031,0.0003,0.00111,0.00087,0.0012,0.00207,0.00023,0.00047,0.00014,0.00111,0.00037,0.00012,0.00348,0.00107,0.00091,0.00016,0.00029,0.00027,0.00031,
0.00012,0.00021,0.00044,0.00013,0.00055,0.00105,0.00011,0.00078,0.00065,0.00033,0.00033,0.00079,0.00075,9e-05,0.00014,0.00021,0.00029,0.00056,0.00066,0.00042,
0.00029,0.00018,0.00021,0.00028,0.00028,9e-05,0.00011,0.00012,0.00013,0.00048,0.00055,0.00056,0.0011,0.00049,0.00037,0.00018,0.00048,0.00035,0.00021,0.00024,
0.00041,0.00043,0.00014,0.00024,0.0003,0.00039,0.00021,0.00136,0.00035,0.00066,0.00074,0.00099,0.00037,0.00028,0.00018,0.00046,0.00102,0.00037,0.79916,0.03624,
0.00995,0.01447,0.00219,0.00567,0.00289,0.00083,0.00035,0.00265,0.00015,0.00011,0.00025,0.00041,0.00047,0.00471,0.00483,0.00274,0.00112,0.00044,0.001,0.0036,
0.01033,0.00043,0.00437,0.01244,0.01647,0.01427,0.00454,0.00393,0.00112,0.00907,0.00108,7e-05,0.00165,0.00192,0.00046,0.00058,0.00047,0.00139,0.0006,0.00017,
0.00025,0.00033,0.0003,0.00015,0.00018,0.00226,0.00122,0.00027,0.00041,0.00059,0.00377,0.00026,0.00187,0.00255,0.00327,0.00404,0.00067,0.00033,0.00084,0.00013,
0.00055,0.00012,0.00022,0.00087,0.0001,0.00019,0.00022,0.00023,5e-05,0.00018,0.0002,4e-05,0.00029,0.00013,0.00053,0.00044,0.00163,0.11922,0.05523,0.00181,
0.00337,0.0021,0.00283,0.00292,0.00344,0.00562,0.00117,0.28153,0.13583,0.0301,0.0041,0.00319,0.00078,0.15227,0.00123,0.00851,0.01743,0.02868,0.00129,0.00114,
0.02049,0.01093,0.00216,0.00497,0.00165,0.00537,0.0042,0.00162,0.00108,0.00558,0.00151,0.00165,0.01429,0.01908,0.00695,0.00389,0.00448,0.01579,0.01474,0.01403,
0.01585,0.01335,0.0002,0.00423,0.0039,0.00068,0.01776,0.01845,0.0051,0.00554,0.00519,0.0115,0.00233,0.00042,0.00873,0.0173,0.00236,0.02852,0.00337,0.00663,
0.01318,0.02202,0.00012,0.00066,0.00041,0.00035,0.00033,0.00038,0.0006,0.0015,0.00106,0.00137,0.0011,0.00029,0.00037,0.00044,0.00054,0.0006,0.00057,0.00042,
0.00024,0.01159,0.00112,0.00029,0.00026,0.00053,0.0004,0.00085,0.00351,0.00024,0.00018,9e-05,0.00023,0.00028,0.00047,0.00053,0.00057,0.00067,0.00049,9e-05,
0.00014,3e-05,0.00034,0.00031,0.00032,0.00012,0.00014,0.0006,0.00026,0.00094,0.00141,0.00018,0.00022,0.00073,0.00012,0.0002,0.00062,0.00016,0.00023,0.00025,
0.00026,0.00038,0.00065,0.00067,0.00135,7e-05,0.00023,0.00032,0.00019,0.00063,0.00025,0.00013,0.00026,0.00045,0.00063,0.00069,0.00011,0.00053,0.00044,0.00052,
0.00039,0.00068,0.00029,0.00011,0.00019,0.00032,0.00018,0.00024,0.00044,0.00038,0.00034,0.00038,0.00036,0.00036,0.00022,0.00029,0.00012,0.00033,0.00025,0.00078,
0.00074,0.00018,0.00015,0.00061,0.00034,0.00011,0.00013,0.00018,0.00017,0.00011,0.00037,0.00048,0.00192,0.00012,0.00035,0.0006,0.00016,0.00035,0.0001,0.00015,
0.00014,0.00017,0.00024,0.00042,0.00015,0.00089,0.00069,0.00022,0.00071,0.00069,0.00053,0.00019,0.00042,0.00017,0.00018,0.00013,0.00038,0.00088,0.0008,0.00077,
0.00041,0.00011,0.00031,0.00026,0.00011,0.00046,0.00031,0.00052,0.00122,0.00025,0.00015,0.00038,0.00044,0.00043,0.00046,0.00337,0.00016,0.00032,0.00112,0.00221,
0.00038,0.0002,0.00054,0.00072,0.00075,0.00051,0.00022,0.00037,0.00095,0.00174,0.00018,0.00084,0.00035,0.00033,0.00144,0.00021,0.00032,0.00025,0.00019,0.0007,
0.00092,0.00059,0.00055,0.00236,0.00201,0.00198,0.00048,0.00094,0.00165,0.00035,0.00022,0.00076,0.00017,0.00041,0.0003,0.00082,0.00057,0.00057,0.00241,0.00012,
6e-05,9e-05,0.0005,0.00029,0.0007,0.00016,0.0003,0.00013,0.0016,0.00044,0.0006,0.00071,0.0002,0.00016,0.0004,0.00128,0.00071,0.00347,0.03009,0.00049,0.00011,
0.00066,0.0004,0.00181,0.00026,0.00411,0.00207,0.00849,0.00335,0.00094,0.00264,0.00232,0.00234,0.00974,0.00021,0.00019,0.00763,0.00049,0.00109,0.00224,0.00013,
0.00091,0.00045,0.00164,0.0004,0.0005,0.00094,0.00057],"max":[0.24979,0.00282,0.00872,0.00322,0.00128,0.00339,0.00014,0.00278,0.00101,0.00146,0.00175,0.00087,
0.00019,0.0002,0.00041,0.00038,0.00032,0.00014,0.00013,0.0002,0.0001,0.00031,0.00016,0.00015,0.00026,0.00022,0.00321,0.13578,0.00688,0.00165,0.00269,0.0034,
0.01611,0.02555,0.00367,0.00438,0.03784,0.01028,0.00136,0.0004,0.00069,0.00073,0.00013,0.00028,0.00104,0.0001,0.00126,0.00081,0.00127,0.00061,0.00011,0.00096,
0.00066,0.00043,0.00017,0.0004,0.00028,0.00018,0.00033,0.00021,0.00052,0.00126,0.00861,0.00285,0.00193,0.01071,0.00043,0.00088,0.00035,0.0021,0.00106,0.00028,
0.00572,0.00169,0.00174,0.00027,0.00049,0.00056,0.00049,0.00022,0.00034,0.00083,0.00021,0.00206,0.00166,0.00018,0.00148,0.00105,0.00061,0.0006,0.00149,0.00139,
0.00023,0.00028,0.00077,0.00057,0.00098,0.00123,0.00068,0.00043,0.0003,0.00035,0.00048,0.0005,0.00032,0.00071,0.00019,0.0002,0.00069,0.00081,0.00113,0.00186,
0.00088,0.00061,0.0004,0.00107,0.00072,0.00031,0.00033,0.00066,0.00071,0.00041,0.00049,0.00068,0.0007,0.00044,0.00228,0.00063,0.00164,0.0014,0.00234,0.00069,
0.00079,0.00044,0.00097,0.0031,0.00063,0.83848,0.05452,0.01712,0.02318,0.004,0.01142,0.00591,0.00245,0.00078,0.00487,0.00063,0.00022,0.00103,0.00174,0.00166,
0.01263,0.0129,0.00904,0.00211,0.00083,0.00199,0.02022,0.04091,0.00109,0.00932,0.02176,0.18697,0.02287,0.00843,0.00667,0.00199,0.01535,0.00441,0.00031,0.00309,
0.00361,0.00167,0.00175,0.00187,0.00483,0.00126,0.00048,0.0005,0.00064,0.00057,0.00031,0.00041,0.003,0.00241,0.00071,0.00059,0.00125,0.0148,0.00083,0.00353,
0.0164,0.01656,0.02589,0.0012,0.00058,0.00147,0.00031,0.00176,0.00033,0.00039,0.00233,0.0002,0.00046,0.00032,0.00041,0.00014,0.00033,0.00054,9e-05,0.00083,
0.00021,0.0014,0.001,0.0044,0.20217,0.11203,0.00493,0.00661,0.00337,0.00408,0.00841,0.00704,0.00907,0.00225,0.49869,0.3188,0.05596,0.00879,0.00523,0.00147,
0.33719,0.00463,0.0121,0.02609,0.07187,0.00266,0.00236,0.06159,0.02359,0.00716,0.0244,0.00881,0.0132,0.0098,0.00484,0.00539,0.01755,0.00902,0.00356,0.0235,
0.19728,0.02154,0.01711,0.02842,0.02951,0.03794,0.03935,0.03041,0.03585,0.00077,0.01774,0.0116,0.00165,0.04349,0.02443,0.01043,0.01372,0.02301,0.02074,0.00926,
0.00123,0.02163,0.03271,0.00655,0.05632,0.01469,0.02191,0.03444,0.03096,0.0004,0.00174,0.00145,0.0006,0.00113,0.00106,0.00154,0.0039,0.00328,0.00342,0.00316,
0.00072,0.00076,0.00126,0.00157,0.00108,0.00143,0.00157,0.00064,0.04796,0.00445,0.00102,0.00078,0.00217,0.0014,0.00343,0.01504,0.00037,0.00029,0.00033,0.00037,
0.00074,0.00128,0.00186,0.0018,0.00234,0.00151,0.00018,0.00033,8e-05,0.00127,0.00058,0.00068,0.00022,0.00026,0.00227,0.00116,0.00217,0.00322,0.00028,0.00039,
0.00171,0.00031,0.00044,0.00219,0.00057,0.00067,0.00103,0.00085,0.00134,0.00162,0.00216,0.00509,0.00031,0.0006,0.00134,0.0004,0.00233,0.00102,0.00052,0.00062,
0.00181,0.00257,0.001,0.00017,0.00239,0.00066,0.00099,0.0021,0.00164,0.00072,0.00034,0.00037,0.0006,0.00037,0.0006,0.00094,0.0009,0.00065,0.00079,0.00076,
0.00081,0.00053,0.00054,0.0004,0.00066,0.00047,0.00162,0.00151,0.00043,0.00031,0.00188,0.00096,0.00043,0.00041,0.00082,0.00031,0.00033,0.00078,0.00083,0.00461,
0.00023,0.0021,0.00406,0.00056,0.00064,0.00017,0.00029,0.00037,0.00032,0.00104,0.00101,0.00023,0.00166,0.00135,0.00046,0.00171,0.00129,0.00089,0.00033,0.00086,
0.00037,0.00059,0.00022,0.00093,0.00374,0.00138,0.00162,0.001,0.00032,0.00057,0.00055,0.00019,0.001,0.00057,0.00086,0.00225,0.0005,0.00033,0.00074,0.00136,
0.00093,0.0009,0.00539,0.00032,0.00072,0.00232,0.00499,0.00114,0.00048,0.00147,0.00172,0.00219,0.00183,0.00065,0.00109,0.0019,0.00705,0.00071,0.00235,0.00116,
0.00088,0.0026,0.00077,0.00094,0.00064,0.00103,0.00185,0.00149,0.0012,0.0014,0.00863,0.00601,0.00877,0.00166,0.00243,0.00645,0.00062,0.00037,0.00148,0.00028,
0.00123,0.00055,0.00187,0.00116,0.00115,0.0048,0.00026,0.00014,0.00016,0.00138,0.00078,0.00309,0.00073,0.00077,0.00034,0.00324,0.00119,0.00134,0.0016,0.0005,
0.00034,0.00104,0.01041,0.00166,0.00611,0.11187,0.0049,0.00025,0.0031,0.00141,0.00305,0.00105,0.00852,0.00636,0.02159,0.00701,0.00162,0.00608,0.0036,0.0049,
0.03929,0.00049,0.00029,0.01448,0.00097,0.00333,0.0144,0.00039,0.00145,0.00091,0.00288,0.00117,0.00105,0.00298,0.001]},"timeline":{"starts":[0,10,20,30,40,50,60,
70,80,90,100,110,120,130,140,150,160,170,180,190,200,210],"ends":[10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,210,213.333],
"scores":{"Music":[0.7845,0.7365,0.8171,0.7956,0.8187,0.8155,0.7926,0.8293,0.8343,0.8049,0.7652,0.8122,0.8121,0.7847,0.8385,0.8029,0.7999,0.7979,0.7786,0.7926,
0.7815,0.7615],"Singing":[0.1186,0.0948,0.1015,0.097,0.103,0.1167,0.0859,0.098,0.1007,0.1155,0.0876,0.0753,0.0683,0.0589,0.0987,0.1358,0.0974,0.0858,0.0589,
0.0578,0.0657,0.1216],"Speech":[0.0556,0.0384,0.0312,0.0988,0.0614,0.0431,0.2498,0.0351,0.033,0.0402,0.0432,0.0283,0.0294,0.032,0.0633,0.0455,0.0501,0.0389,
0.0689,0.0584,0.0932,0.0547]}},"embedding_dim":16,"embedding":[0,0.004956643,0,0,0,0.007540384,0,0,0,0,0,0,0.40660527,0,0,0.62577355]}`

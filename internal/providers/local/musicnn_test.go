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
	musicnn "github.com/angels-you/air/services/musicnn/client"
)

// musicnnResult decodes the fixture the way the client does.
func musicnnResult(t *testing.T) *musicnn.Result {
	t.Helper()

	var r musicnn.Result
	err := json.Unmarshal([]byte(musicnnAnswer), &r)
	if err != nil {
		t.Fatal(err)
	}

	return &r
}

// musicnnFile is a prepared audio file of the service spec.
func musicnnFile(t *testing.T) *audio.File {
	t.Helper()

	path := filepath.Join(t.TempDir(), "audio_16000_mono.wav")
	os.WriteFile(path, []byte("RIFF-not-really"), 0o600)

	return &audio.File{Path: path, Spec: audio.WAV16Mono, Duration: 245.832}
}

// musicnnLabels are the labels of a tag list with their scores.
func musicnnLabels(t *testing.T, v any) map[string]float64 {
	t.Helper()

	list, _ := v.([]any)
	out := map[string]float64{}
	last := 2.0
	for _, item := range list {
		m := item.(map[string]any)
		score := m["score"].(float64)
		peak, std := m["max"].(float64), m["std"].(float64)
		if score > last || score < musicnnFloor || score > 1 || peak < score || peak > 1 || std < 0 {
			t.Fatal("order or range", m)
		}

		last = score
		out[m["label"].(string)] = score
	}

	return out
}

// TestMusiCNNTables checks the bucket tables against the vocabularies of
// the models (musicnn/configuration.py): every one of the 50+50 tags has
// a bucket and no bucket name is unknown.
func TestMusiCNNTables(t *testing.T) {
	mtt := "guitar,classical,slow,techno,strings,drums,electronic,rock,fast,piano,ambient,beat,violin,vocal,synth,female,indian,opera,male,singing,vocals,no vocals,harpsichord,loud,quiet,flute,woman,male vocal,no vocal,pop,soft,sitar,solo,man,classic,choir,voice,new age,dance,male voice,female vocal,beats,harp,cello,no voice,weird,country,metal,female voice,choral"
	msd := "rock,pop,alternative,indie,electronic,female vocalists,dance,00s,alternative rock,jazz,beautiful,metal,chillout,male vocalists,classic rock,soul,indie rock,Mellow,electronica,80s,folk,90s,chill,instrumental,punk,oldies,blues,hard rock,ambient,acoustic,experimental,female vocalist,guitar,Hip-Hop,70s,party,country,easy listening,sexy,catchy,funk,electro,heavy metal,Progressive rock,60s,rnb,indie pop,sad,House,happy"

	known := map[string]bool{}
	for _, b := range musicnnBuckets {
		known[b] = true
	}

	for name, c := range map[string]struct {
		labels string
		table  map[string]string
	}{
		musicnn.ModelMTT: {mtt, musicnnMTT},
		musicnn.ModelMSD: {msd, musicnnMSD},
	} {
		labels := strings.Split(c.labels, ",")
		if len(labels) != 50 || len(c.table) != 50 {
			t.Fatalf("%s: %d labels, %d rows", name, len(labels), len(c.table))
		}

		for _, l := range labels {
			b, ok := c.table[strings.ToLower(l)]
			if !ok || !known[b] {
				t.Errorf("%s: tag %q has bucket %q", name, l, b)
			}
		}
	}

	// the same word is sorted by the table of its own model; unknown tags go to tags
	if musicnnBucket(musicnn.ModelMSD, "guitar") != "instruments" || musicnnBucket(musicnn.ModelMTT, "soft") != "moods" ||
		musicnnBucket(musicnn.ModelMSD, "soft") != "tags" || musicnnBucket("MSD_musicnn_big", "90s") != "eras" {
		t.Error("musicnnBucket")
	}
}

// TestMusiCNNOutput maps a real answer of the service (track
// non-ai-no-vocals, scores as returned, vectors rounded to 4 decimals).
func TestMusiCNNOutput(t *testing.T) {
	r := musicnnResult(t)
	out := musicnnOutput(r, "", true)

	if out.Model != musicnn.ModelMSD || out.Version != "0.1.0" || out.Partial || len(out.Warnings) != 0 || out.ElapsedMS != r.ElapsedMS {
		t.Fatalf("%+v", out)
	}

	// whole windows only
	if out.AudioSeconds == nil || *out.AudioSeconds != 245.344 || out.Features["windows"] != 82 || out.Features["window_seconds"] != 2.992 {
		t.Fatal("windows", out.AudioSeconds, out.Features)
	}

	// typed buckets are of MSD_musicnn alone
	if out.Data["score_type"] != "sigmoid_tag_activation_msd_musicnn" || out.Data["tags_model"] != musicnn.ModelMSD || out.Data["tags_dataset"] != "Million Song Dataset" {
		t.Fatal(out.Data["score_type"], out.Data["tags_model"])
	}

	genres := musicnnLabels(t, out.Data["genres"])
	if list := out.Data["genres"].([]any); list[0].(map[string]any)["label"] != "electronic" {
		t.Fatal("top genre", list[0])
	}

	// labels are lower case, an MTT only tag is not in the typed genres
	if _, ok := genres["house"]; !ok {
		t.Error("house", genres)
	}
	if _, ok := genres["techno"]; ok {
		t.Error("an MTT tag in the MSD genres")
	}

	// nothing under the floor: rock is 0.006 on this track
	if _, ok := genres["rock"]; ok {
		t.Error("rock passed the floor")
	}

	// the other model keeps its own block and score type
	block, _ := out.Data["mtt_musicnn"].(map[string]any)
	if block["score_type"] != "sigmoid_tag_activation_mtt_musicnn" || block["dataset"] != "MagnaTagATune" {
		t.Fatal(block)
	}

	mtt := musicnnLabels(t, block["genres"])
	if list := block["genres"].([]any); list[0].(map[string]any)["label"] != "techno" {
		t.Fatal("top MTT genre", list[0])
	}

	// the same tag of two models stays two numbers
	if mtt["electronic"] == genres["electronic"] || mtt["electronic"] == 0 {
		t.Error("electronic", mtt["electronic"], genres["electronic"])
	}

	instruments := musicnnLabels(t, block["instruments"])
	if _, ok := instruments["drums"]; !ok {
		t.Error("drums", instruments)
	}

	// an instrumental track: the no vocals tags of MTT lead its vocals bucket
	vocals := block["vocals"].([]any)
	if top := vocals[0].(map[string]any)["label"].(string); !strings.HasPrefix(top, "no ") {
		t.Error("vocals of an instrumental", vocals)
	}

	if _, ok := out.Data["msd_musicnn"]; ok {
		t.Error("the primary model is repeated")
	}

	// parse reads the typed buckets
	res := &models.ProviderResult{}
	parse(res, out, "musicnn", "sha", 0)
	if res.Out.Tags == nil || len(res.Out.Tags.Genres) != len(genres) || res.Out.Tags.Genres[0].Label != "electronic" ||
		res.Out.Tags.Genres[0].ScoreType != "sigmoid_tag_activation_msd_musicnn" || *res.Out.Tags.Genres[0].Score != genres["electronic"] {
		t.Fatalf("parsed tags: %+v", res.Out.Tags)
	}

	// one embedding per model: unit vectors of two spaces
	if len(out.Embeddings) != 2 || len(res.Out.Embeddings) != 2 {
		t.Fatal("embeddings", len(out.Embeddings))
	}

	for i, name := range []string{musicnn.ModelMSD, musicnn.ModelMTT} {
		e := res.Out.Embeddings[i]
		if e.Type != models.EmbeddingAudio || e.Provider != "musicnn" || e.Model != name || e.Version != "0.1.0" || e.Dimensions != 200 || len(e.Vector) != 200 ||
			e.Normalized == nil || !*e.Normalized || e.Aggregation != "mean_pooling" || e.Segments != 82 || e.SourceHash != "sha" {
			t.Fatalf("embedding %d: %+v", i, e)
		}

		var sum float64
		for _, v := range e.Vector {
			sum += float64(v) * float64(v)
		}
		if math.Abs(math.Sqrt(sum)-1) > 1e-3 {
			t.Error("not a unit vector", name, math.Sqrt(sum))
		}
	}

	// the published data survives the sanitizer whole
	data := providers.Sanitize(dropLarge(out.Data))
	item := data["mtt_musicnn"].(map[string]any)["genres"].([]any)[0].(map[string]any)
	if item["label"] != "techno" || item["score"] == nil || data["score_note"] == nil {
		t.Error("sanitized", item)
	}
}

// TestMusiCNNOutputVariants covers the primary model choice, switched off
// embeddings and broken values.
func TestMusiCNNOutputVariants(t *testing.T) {

	// MTT as the model of the typed tags
	out := musicnnOutput(musicnnResult(t), musicnn.ModelMTT, false)
	if out.Model != musicnn.ModelMTT || out.Data["score_type"] != "sigmoid_tag_activation_mtt_musicnn" || out.Data["msd_musicnn"] == nil || out.Data["mtt_musicnn"] != nil {
		t.Fatal(out.Model, out.Data["score_type"])
	}

	if len(out.Embeddings) != 0 {
		t.Error("embeddings were not asked")
	}

	if _, ok := out.Data["instruments"]; !ok {
		t.Error("MTT instruments")
	}

	// a model the service did not run: the first one with a warning
	out = musicnnOutput(musicnnResult(t), "MSD_musicnn_big", false)
	if out.Model != musicnn.ModelMSD || len(out.Warnings) != 1 || !strings.Contains(out.Warnings[0], "MSD_musicnn_big") {
		t.Fatal(out.Model, out.Warnings)
	}

	// broken embeddings are dropped, the tags stay
	r := musicnnResult(t)
	r.Models[0].Embedding[3] = float32(math.NaN())
	r.Models[1].Embedding = r.Models[1].Embedding[:10]
	out = musicnnOutput(r, "", true)
	if len(out.Embeddings) != 0 || !out.Partial || len(out.Warnings) != 2 || out.Data["genres"] == nil {
		t.Fatal(len(out.Embeddings), out.Partial, out.Warnings)
	}

	// not a unit vector
	r = musicnnResult(t)
	for i := range r.Models[0].Embedding {
		r.Models[0].Embedding[i] *= 3
	}
	out = musicnnOutput(r, "", true)
	if len(out.Embeddings) != 1 || out.Embeddings[0].Model != musicnn.ModelMTT || !out.Partial {
		t.Fatal(len(out.Embeddings), out.Partial)
	}

	// tags without a score are unknown, not zero
	r = musicnnResult(t)
	for i := range r.Models[0].Tags {
		r.Models[0].Tags[i].Mean = nil
	}
	out = musicnnOutput(r, "", false)
	if out.Data["genres"] != nil || !out.Partial || out.Data["mtt_musicnn"] == nil {
		t.Fatal(out.Data["genres"], out.Partial)
	}
}

// TestMusiCNNService runs the adapter against a fake service.
func TestMusiCNNService(t *testing.T) {
	f := musicnnFile(t)

	var query string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.Write([]byte(`{"status":"ok","ready":true,"models":["MSD_musicnn","MTT_musicnn"],"version":"0.1.0"}`))
			return
		}

		body, _ := io.ReadAll(r.Body)
		if r.URL.Path != "/v1/analyze" || string(body) != "RIFF-not-really" || r.Header.Get("Authorization") != "Bearer secret" {
			t.Error("bad upload", r.URL.Path)
		}

		query = r.URL.RawQuery
		w.Write([]byte(musicnnAnswer))
	}))
	defer srv.Close()

	a := NewMusiCNN(ServiceConfig{Enabled: true, URL: srv.URL, APIKey: "secret"})
	if a.Name() != "musicnn" || a.spec.Name() != audio.WAV16Mono.Name() || a.Check() != nil {
		t.Fatal("service", a.Name(), a.spec)
	}

	err := a.ping(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	opts := models.DefaultOptions()
	opts.AudioEmbeddings = true
	out, err := a.run(context.Background(), &providers.Request{Options: opts}, f)
	if err != nil {
		t.Fatal(err)
	}

	if !strings.Contains(query, "embeddings=true") || len(out.Embeddings) != 2 || out.Model != musicnn.ModelMSD {
		t.Fatal(query, len(out.Embeddings))
	}

	// embeddings switched off by the job: not asked, not returned
	opts.AudioEmbeddings = false
	out, err = a.run(context.Background(), &providers.Request{Options: opts}, f)
	if err != nil || !strings.Contains(query, "embeddings=false") || len(out.Embeddings) != 0 {
		t.Fatal(err, query)
	}
}

// TestMusiCNNErrors maps the error answers of the service.
func TestMusiCNNErrors(t *testing.T) {
	f := musicnnFile(t)

	status, body := 200, ""
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(status)
		w.Write([]byte(body))
	}))

	a := NewMusiCNN(ServiceConfig{Enabled: true, URL: srv.URL})
	req := &providers.Request{Options: models.DefaultOptions()}

	for _, c := range []struct {
		status int
		body   string
		code   string
		retry  bool
	}{
		{429, `{"error":"busy, retry later","code":"busy"}`, models.CodeRateLimited, true},
		{422, `{"error":"audio shorter than 2.98 seconds","code":"too_short"}`, models.CodeTooShort, false},
		{422, `{"error":"cannot decode audio","code":"invalid_audio"}`, models.CodeInvalidAudio, false},
		{413, `{"error":"upload too large","code":"too_large"}`, models.CodeInvalidAudio, false},
		{503, `starting`, models.CodeModelUnavailable, false},
		{500, `{"error":"analysis failed","code":"internal"}`, models.CodeInternal, true},
		{200, `{"models":[]}`, models.CodeBadResponse, false},
		{200, `not json`, models.CodeBadResponse, false},
	} {
		status, body = c.status, c.body

		_, err := a.run(context.Background(), req, f)
		var e *models.ProviderError
		if !errors.As(err, &e) || e.Code != c.code || e.Retryable != c.retry {
			t.Errorf("%d %s: %v", c.status, c.body, err)
		}
	}

	// not ready and down are ping errors
	status, body = 200, `{"status":"ok","ready":false,"models":[]}`
	if a.ping(context.Background()) == nil {
		t.Error("a service without models is ready")
	}

	status, body = 503, `starting`
	if a.ping(context.Background()) == nil {
		t.Error("503 is ready")
	}

	srv.Close()
	if a.ping(context.Background()) == nil {
		t.Error("a closed service is ready")
	}

	_, err := a.run(context.Background(), req, f)
	var e *models.ProviderError
	if !errors.As(err, &e) || e.Code != models.CodeProviderUnavailable || !e.Retryable {
		t.Errorf("down: %v", err)
	}

	// a cancelled job is not a provider error
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = a.run(ctx, req, f)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled: %v", err)
	}

	// a missing file never reaches the service
	_, err = a.run(context.Background(), req, &audio.File{Path: filepath.Join(t.TempDir(), "none.wav")})
	if err == nil {
		t.Error("a missing file passed")
	}
}

// musicnnAnswer is the answer of the service for tests/music/non-ai-no-vocals
// (16 kHz mono wav, both models), embeddings rounded to 4 decimals.
const musicnnAnswer = `{
"library": "musicnn", "version": "0.1.0", "revision": "", "duration_seconds": 245.832, "analyzed_seconds": 245.344, "sample_rate": 16000, "window_seconds": 2.992, "windows": 82, "elapsed_ms": 3378,
"models": [
{"model": "MSD_musicnn", "dataset": "Million Song Dataset", "score_type": "sigmoid_tag_activation", "embedding_dim": 200, "embedding_layer": "penultimate", "embedding_aggregation": "mean_pooling", "embedding_normalized": true, "embedding_norm": 8.723801,
"tags": [
{"tag": "rock", "mean": 0.038629, "max": 0.069656, "min": 0.019557, "std": 0.010936},
{"tag": "pop", "mean": 0.050381, "max": 0.104485, "min": 0.022218, "std": 0.020499},
{"tag": "alternative", "mean": 0.031779, "max": 0.054945, "min": 0.016305, "std": 0.007865},
{"tag": "indie", "mean": 0.042458, "max": 0.088903, "min": 0.024275, "std": 0.012323},
{"tag": "electronic", "mean": 0.483242, "max": 0.558367, "min": 0.363169, "std": 0.039477},
{"tag": "female vocalists", "mean": 0.03919, "max": 0.087119, "min": 0.020942, "std": 0.015449},
{"tag": "dance", "mean": 0.212445, "max": 0.351234, "min": 0.132041, "std": 0.044231},
{"tag": "00s", "mean": 0.016375, "max": 0.020283, "min": 0.012369, "std": 0.001795},
{"tag": "alternative rock", "mean": 0.00676, "max": 0.014912, "min": 0.00251, "std": 0.002438},
{"tag": "jazz", "mean": 0.019876, "max": 0.133152, "min": 0.003184, "std": 0.019781},
{"tag": "beautiful", "mean": 0.008056, "max": 0.01083, "min": 0.00526, "std": 0.001198},
{"tag": "metal", "mean": 0.002999, "max": 0.011859, "min": 0.000391, "std": 0.0022},
{"tag": "chillout", "mean": 0.065124, "max": 0.106326, "min": 0.034948, "std": 0.01827},
{"tag": "male vocalists", "mean": 0.005612, "max": 0.010038, "min": 0.003398, "std": 0.001346},
{"tag": "classic rock", "mean": 0.004156, "max": 0.010583, "min": 0.002024, "std": 0.001702},
{"tag": "soul", "mean": 0.010765, "max": 0.02253, "min": 0.003241, "std": 0.004318},
{"tag": "indie rock", "mean": 0.011364, "max": 0.030839, "min": 0.005166, "std": 0.004209},
{"tag": "Mellow", "mean": 0.00663, "max": 0.008533, "min": 0.004768, "std": 0.000874},
{"tag": "electronica", "mean": 0.137718, "max": 0.167766, "min": 0.097773, "std": 0.015998},
{"tag": "80s", "mean": 0.008906, "max": 0.024637, "min": 0.002033, "std": 0.005324},
{"tag": "folk", "mean": 0.004772, "max": 0.010563, "min": 0.002307, "std": 0.00179},
{"tag": "90s", "mean": 0.012439, "max": 0.021761, "min": 0.005615, "std": 0.003962},
{"tag": "chill", "mean": 0.014625, "max": 0.021614, "min": 0.007794, "std": 0.003477},
{"tag": "instrumental", "mean": 0.021599, "max": 0.046553, "min": 0.007018, "std": 0.007709},
{"tag": "punk", "mean": 0.002692, "max": 0.011246, "min": 0.000327, "std": 0.002214},
{"tag": "oldies", "mean": 0.001441, "max": 0.004008, "min": 0.000427, "std": 0.000672},
{"tag": "blues", "mean": 0.006898, "max": 0.047621, "min": 0.001403, "std": 0.007328},
{"tag": "hard rock", "mean": 0.002611, "max": 0.006347, "min": 0.000729, "std": 0.001199},
{"tag": "ambient", "mean": 0.042625, "max": 0.078147, "min": 0.014077, "std": 0.014737},
{"tag": "acoustic", "mean": 0.005636, "max": 0.010845, "min": 0.00289, "std": 0.001684},
{"tag": "experimental", "mean": 0.031701, "max": 0.075343, "min": 0.012958, "std": 0.013178},
{"tag": "female vocalist", "mean": 0.004052, "max": 0.009074, "min": 0.002127, "std": 0.001584},
{"tag": "guitar", "mean": 0.00463, "max": 0.023857, "min": 0.001403, "std": 0.003145},
{"tag": "Hip-Hop", "mean": 0.01311, "max": 0.029595, "min": 0.005169, "std": 0.005538},
{"tag": "70s", "mean": 0.002732, "max": 0.005417, "min": 0.00107, "std": 0.00094},
{"tag": "party", "mean": 0.017205, "max": 0.020999, "min": 0.01232, "std": 0.001891},
{"tag": "country", "mean": 0.001213, "max": 0.003691, "min": 0.000243, "std": 0.00074},
{"tag": "easy listening", "mean": 0.00359, "max": 0.006119, "min": 0.001763, "std": 0.000899},
{"tag": "sexy", "mean": 0.008932, "max": 0.013858, "min": 0.005414, "std": 0.001839},
{"tag": "catchy", "mean": 0.003609, "max": 0.004902, "min": 0.002376, "std": 0.000621},
{"tag": "funk", "mean": 0.021055, "max": 0.04965, "min": 0.006961, "std": 0.00875},
{"tag": "electro", "mean": 0.179101, "max": 0.259912, "min": 0.079267, "std": 0.03049},
{"tag": "heavy metal", "mean": 0.001235, "max": 0.005166, "min": 0.000198, "std": 0.00088},
{"tag": "Progressive rock", "mean": 0.006407, "max": 0.014203, "min": 0.003402, "std": 0.00201},
{"tag": "60s", "mean": 0.001129, "max": 0.002779, "min": 0.000368, "std": 0.000513},
{"tag": "rnb", "mean": 0.006599, "max": 0.017405, "min": 0.002147, "std": 0.002963},
{"tag": "indie pop", "mean": 0.005489, "max": 0.011506, "min": 0.002921, "std": 0.001782},
{"tag": "sad", "mean": 0.0019, "max": 0.002595, "min": 0.001233, "std": 0.000314},
{"tag": "House", "mean": 0.206817, "max": 0.324701, "min": 0.089647, "std": 0.043075},
{"tag": "happy", "mean": 0.002035, "max": 0.002873, "min": 0.001331, "std": 0.000376}
],
"embedding": [-0.006, -0.0087, -0.0326, -0.0315, -0.0397, 0.1486, -0.0295, -0.0439, -0.0088, -0.0222, 0.1663, 0.0627, -0.0128, -0.0216, -0.0398, -0.0964, -0.025,
-0.0087, -0.0442, -0.0399, 0.1672, -0.0268, -0.0368, -0.0067, 0.0103, -0.0889, -0.0142, 0.1703, 0.1614, -0.0133, 0.0606, -0.0276, 0.0488, -0.0148,
0.0353, 0.1241, -0.0367, 0.1763, -0.0428, 0.1389, -0.0045, -0.0563, -0.0323, 0.0175, -0.0344, -0.0274, 0.1803, 0.0925, -0.0293, -0.0443, 0.1292,
-0.0212, -0.0275, -0.0264, -0.0326, -0.0865, -0.0335, 0.0745, -0.0341, -0.035, -0.0286, -0.0349, -0.0448, -0.0252, -0.034, 0.0392, -0.0239, -0.0066,
0.1367, -0.0464, -0.0626, -0.031, -0.0373, 0.1515, -0.0432, 0.0831, 0.002, 0.0804, -0.025, -0.0163, 0.1005, -0.0249, 0.1367, 0.0875, -0.078, 0.0155,
-0.0265, 0.0193, 0.0775, 0.0555, 0.0444, -0.0375, -0.0165, 0.1446, -0.0504, 0.0085, 0.0227, 0.0585, 0.1344, 0.0953, -0.0152, -0.0119, 0.0756, -0.035,
-0.0072, -0.0264, -0.0471, 0.064, -0.0276, 0.0806, -0.047, 0.0319, 0.0245, -0.0288, -0.0298, 0.0806, -0.0346, 0.0735, 0.0674, 0.0915, -0.0179, -0.084,
0.0931, -0.0517, -0.0541, -0.0942, -0.0464, -0.0384, -0.0116, -0.0527, 0.178, 0.0452, 0.0311, -0.0121, -0.1001, 0.0183, -0.0326, -0.0059, -0.0305,
-0.0261, -0.0561, 0.0543, 0.1546, 0.0967, 0.0619, 0.0789, 0.0387, 0.0233, 0.161, 0.1611, 0.1144, 0.0355, 0.1174, -0.0723, 0.143, -0.0191, -0.0183,
0.1564, -0.0179, 0.1608, -0.0865, -0.0138, -0.0225, -0.036, -0.0186, -0.0282, -0.0115, -0.0857, -0.021, 0.0399, 0.0701, 0.1476, -0.028, 0.1188,
-0.0355, -0.0925, -0.0088, 0.0268, -0.0998, -0.032, 0.0029, 0.1157, -0.0512, -0.0161, -0.0399, 0.0522, 0.0802, 0.0603, -0.0206, -0.0461, 0.0235,
-0.0346, -0.0268, -0.0215, 0.0979, -0.0304, -0.0367, -0.0069, 0.0315, -0.0336]
},
{"model": "MTT_musicnn", "dataset": "MagnaTagATune", "score_type": "sigmoid_tag_activation", "embedding_dim": 200, "embedding_layer": "penultimate", "embedding_aggregation": "mean_pooling", "embedding_normalized": true, "embedding_norm": 8.556634,
"tags": [
{"tag": "guitar", "mean": 0.02967, "max": 0.120493, "min": 0.00345, "std": 0.027799},
{"tag": "classical", "mean": 0.001607, "max": 0.012332, "min": 2.7e-05, "std": 0.002},
{"tag": "slow", "mean": 0.026994, "max": 0.069482, "min": 0.009744, "std": 0.013242},
{"tag": "techno", "mean": 0.642904, "max": 0.797034, "min": 0.374796, "std": 0.085998},
{"tag": "strings", "mean": 0.001951, "max": 0.010081, "min": 4.8e-05, "std": 0.002071},
{"tag": "drums", "mean": 0.204707, "max": 0.530146, "min": 0.033087, "std": 0.140631},
{"tag": "electronic", "mean": 0.430243, "max": 0.594604, "min": 0.204277, "std": 0.07544},
{"tag": "rock", "mean": 0.007696, "max": 0.026797, "min": 0.001041, "std": 0.00564},
{"tag": "fast", "mean": 0.097431, "max": 0.196242, "min": 0.051379, "std": 0.02803},
{"tag": "piano", "mean": 0.00334, "max": 0.009157, "min": 0.000747, "std": 0.002145},
{"tag": "ambient", "mean": 0.016816, "max": 0.043782, "min": 0.004262, "std": 0.009527},
{"tag": "beat", "mean": 0.432166, "max": 0.697188, "min": 0.177196, "std": 0.127545},
{"tag": "violin", "mean": 0.000579, "max": 0.006955, "min": 0, "std": 0.001122},
{"tag": "vocal", "mean": 0.004193, "max": 0.018824, "min": 0.000515, "std": 0.00382},
{"tag": "synth", "mean": 0.191052, "max": 0.343832, "min": 0.054364, "std": 0.06412},
{"tag": "female", "mean": 0.008136, "max": 0.062609, "min": 0.000664, "std": 0.010422},
{"tag": "indian", "mean": 0.001464, "max": 0.010383, "min": 2.3e-05, "std": 0.001929},
{"tag": "opera", "mean": 0.000168, "max": 0.002671, "min": 3e-06, "std": 0.000331},
{"tag": "male", "mean": 0.002596, "max": 0.023536, "min": 0.000213, "std": 0.003041},
{"tag": "singing", "mean": 0.00223, "max": 0.010828, "min": 0.000286, "std": 0.002083},
{"tag": "vocals", "mean": 0.004858, "max": 0.019535, "min": 0.000804, "std": 0.003805},
{"tag": "no vocals", "mean": 0.051053, "max": 0.07576, "min": 0.03177, "std": 0.009622},
{"tag": "harpsichord", "mean": 4.2e-05, "max": 0.00039, "min": 0, "std": 5.9e-05},
{"tag": "loud", "mean": 0.00388, "max": 0.012144, "min": 0.000513, "std": 0.003461},
{"tag": "quiet", "mean": 0.002771, "max": 0.006472, "min": 0.000902, "std": 0.001289},
{"tag": "flute", "mean": 0.001879, "max": 0.007921, "min": 7e-06, "std": 0.002083},
{"tag": "woman", "mean": 0.005018, "max": 0.038753, "min": 0.000374, "std": 0.006631},
{"tag": "male vocal", "mean": 0.002311, "max": 0.018814, "min": 0.00017, "std": 0.002599},
{"tag": "no vocal", "mean": 0.050309, "max": 0.07188, "min": 0.033038, "std": 0.008175},
{"tag": "pop", "mean": 0.012716, "max": 0.041135, "min": 0.003673, "std": 0.008014},
{"tag": "soft", "mean": 0.00305, "max": 0.006234, "min": 0.001291, "std": 0.001339},
{"tag": "sitar", "mean": 0.000141, "max": 0.000958, "min": 2e-06, "std": 0.000197},
{"tag": "solo", "mean": 0.003888, "max": 0.01737, "min": 0.001075, "std": 0.003158},
{"tag": "man", "mean": 0.001588, "max": 0.01342, "min": 0.000149, "std": 0.001719},
{"tag": "classic", "mean": 0.000227, "max": 0.001549, "min": 4e-06, "std": 0.000268},
{"tag": "choir", "mean": 0.000128, "max": 0.001076, "min": 2e-06, "std": 0.000179},
{"tag": "voice", "mean": 0.005489, "max": 0.021723, "min": 0.00112, "std": 0.004211},
{"tag": "new age", "mean": 0.009614, "max": 0.022946, "min": 0.002392, "std": 0.00532},
{"tag": "dance", "mean": 0.086658, "max": 0.188555, "min": 0.033272, "std": 0.039542},
{"tag": "male voice", "mean": 0.002408, "max": 0.015603, "min": 0.000273, "std": 0.002132},
{"tag": "female vocal", "mean": 0.004189, "max": 0.031889, "min": 0.000317, "std": 0.005368},
{"tag": "beats", "mean": 0.187814, "max": 0.374213, "min": 0.058083, "std": 0.080972},
{"tag": "harp", "mean": 8.1e-05, "max": 0.000443, "min": 5e-06, "std": 7.7e-05},
{"tag": "cello", "mean": 0.000299, "max": 0.004267, "min": 0, "std": 0.0007},
{"tag": "no voice", "mean": 0.04582, "max": 0.064274, "min": 0.032561, "std": 0.006726},
{"tag": "weird", "mean": 0.0314, "max": 0.059935, "min": 0.012847, "std": 0.010298},
{"tag": "country", "mean": 0.00115, "max": 0.006932, "min": 0.000174, "std": 0.001346},
{"tag": "metal", "mean": 0.000208, "max": 0.001133, "min": 5e-06, "std": 0.000254},
{"tag": "female voice", "mean": 0.002609, "max": 0.01439, "min": 0.000208, "std": 0.002887},
{"tag": "choral", "mean": 0.000101, "max": 0.000767, "min": 2e-06, "std": 0.000134}
],
"embedding": [-0.0089, 0.0406, 0.1209, -0.0006, -0.0085, 0.0427, 0.0428, 0.0432, -0.0028, -0.0741, 0.1031, 0.0103, -0.0539, -0.002, 0.0862, 0.1334, -0.003,
-0.0289, -0.0039, -0.0085, 0.0344, 0.1229, -0.0648, 0.053, 0.0431, -0.0131, -0.0047, 0.0897, -0.0057, -0.0508, 0.0514, -0.0082, 0.0622, -0.0221,
-0.0097, 0.0674, -0.0283, -0.0046, 0.0414, -0.0078, 0.0026, 0.034, -0.0123, -0.0114, 0.0701, -0.0049, -0.0363, 0.0888, 0.037, -0.0176, 0.0458, 0.0282,
0.0066, -0.0025, 0.1314, -0.0145, 0.0992, -0.0003, 0.1017, 0.13, 0.0146, 0.09, 0.1339, -0.0049, 0.0305, 0.1431, -0.0107, 0.0741, -0.0125, 0.0333,
-0.0029, -0.0066, -0.0318, 0.0002, 0.0632, -0.0101, 0.0348, -0.0054, -0.0009, -0.0039, -0.0344, 0.0979, -0.0058, -0.0468, -0.0164, 0.0025, 0.1377,
-0.0005, 0.1055, 0.2481, 0.0752, -0.029, -0.0161, 0.1036, -0.037, -0.0174, 0.2064, 0.0058, -0.0065, -0.0107, -0.0108, 0.0159, -0.0084, 0.3536, 0.0329,
0.1678, 0.0069, -0.0041, 0.0713, -0.0035, 0.0703, -0.0196, 0.0606, -0.0277, -0.0082, -0.0111, -0.0084, -0.0628, 0.0391, -0.0439, -0.0162, -0.0068,
-0.0828, -0.0037, -0.0242, -0.0087, 0.1207, 0.1974, -0.0046, 0.0066, -0.0109, 0.0001, 0.0658, 0.1154, -0.0076, 0.1015, 0.0522, -0.007, -0.0369,
0.0114, -0.0031, -0.0328, 0.0085, 0.1591, 0.0114, 0.0189, -0.007, -0.0835, 0.0326, -0.0683, 0.0709, 0.1991, 0.0491, -0.0616, -0.0063, 0.1199, -0.0133,
0.061, -0.0047, 0.1904, -0.0117, 0.0246, -0.0228, 0.0118, -0.0119, -0.0307, 0.001, 0.0533, 0.1118, 0.1137, -0.0024, 0.0512, 0.0366, -0.0093, -0.0144,
-0.0085, 0.129, 0.1113, 0.129, -0.0063, 0.0167, 0.0781, 0.0347, -0.0161, 0.0132, 0.2328, -0.0058, 0.0976, 0.0405, -0.0085, 0.0271, -0.0622, -0.0386,
-0.0115, 0.0149, -0.0241, -0.0452, -0.003, -0.0051, 0.0107]
}
]}`

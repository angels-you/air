package airgrpc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"

	"github.com/angels-you/air/client"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/proto"
)

// fake is a proto.AirServer that records the call and answers a fixed
// report or error.
type fake struct {
	proto.UnimplementedAirServer

	mu       sync.Mutex
	calls    int
	md       metadata.MD
	job      []byte
	deadline bool

	report []byte
	err    error
}

// Analyze records the call and answers.
func (a *fake) Analyze(ctx context.Context, in *proto.Job) (*proto.Report, error) {
	a.mu.Lock()
	defer a.mu.Unlock()

	a.calls++
	a.md, _ = metadata.FromIncomingContext(ctx)
	a.job = in.GetJson()
	_, a.deadline = ctx.Deadline()

	if a.err != nil {
		return nil, a.err
	}

	return &proto.Report{Json: a.report}, nil
}

// seen is the number of calls that reached the fake.
func (a *fake) seen() int {
	a.mu.Lock()
	defer a.mu.Unlock()

	return a.calls
}

// rig is a fake server on a real listener and a client dialed to it.
type rig struct {
	t      *testing.T
	fake   *fake
	server *grpc.Server
	client *Client
}

// newRig starts the fake and dials it with token.
func newRig(t *testing.T, token string) *rig {
	t.Helper()

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}

	a := &rig{t: t, fake: &fake{}, server: grpc.NewServer()}
	proto.RegisterAirServer(a.server, a.fake)
	go a.server.Serve(lis)

	a.client, err = Dial(lis.Addr().String(), false, token)
	if err != nil {
		t.Fatal(err)
	}

	t.Cleanup(a.stop)
	return a
}

// stop closes the client and the server.
func (a *rig) stop() {
	a.client.Close()
	a.server.Stop()
}

// reply makes the fake answer with a report of status and id.
func (a *rig) reply(status string, id any) {
	a.t.Helper()

	data, err := json.Marshal(map[string]any{"status": status, "id": id, "job_id": "j"})
	if err != nil {
		a.t.Fatal(err)
	}

	a.fake.report = data
}

// job is a valid job.
func (a *rig) job() *models.Job {
	return &models.Job{ID: int64(1), URL: "https://storage.example.com/a.flac"}
}

// TestProgressLegacy calls the unary handler once when streaming is unimplemented.
func TestProgressLegacy(t *testing.T) {
	a := newRig(t, "secret")
	a.reply("complete", 1)
	var events updates
	res, err := a.client.AnalyzeWithProgress(t.Context(), a.job(), events.receive)
	if err != nil || res.Status != models.StatusComplete || a.fake.seen() != 1 || len(events.got) != 0 {
		t.Fatalf("result = %+v, err = %v, calls = %d", res, err, a.fake.seen())
	}
}

// TestTokenSent checks the bearer token reaches the server.
func TestTokenSent(t *testing.T) {
	a := newRig(t, "secret")
	a.reply("complete", 1)

	_, err := a.client.Analyze(context.Background(), a.job())
	if err != nil {
		t.Fatal(err)
	}

	got := a.fake.md.Get("authorization")
	if len(got) != 1 || got[0] != "Bearer secret" {
		t.Fatalf("authorization = %v", got)
	}
}

// TestNoTokenNoHeader checks an empty token sends no header.
func TestNoTokenNoHeader(t *testing.T) {
	a := newRig(t, "")
	a.reply("complete", 1)

	_, err := a.client.Analyze(context.Background(), a.job())
	if err != nil {
		t.Fatal(err)
	}

	if got := a.fake.md.Get("authorization"); len(got) != 0 {
		t.Fatalf("authorization = %v", got)
	}
}

// TestJobFilled checks job_id and created are filled when empty.
func TestJobFilled(t *testing.T) {
	a := newRig(t, "")
	a.reply("complete", 1)

	job := a.job()
	job.Artist = "TFNY"

	_, err := a.client.Analyze(context.Background(), job)
	if err != nil {
		t.Fatal(err)
	}

	var got models.Job
	err = json.Unmarshal(a.fake.job, &got)
	if err != nil {
		t.Fatal(err)
	}

	if got.JobID == "" || got.JobID != job.JobID {
		t.Fatalf("job_id = %q, job has %q", got.JobID, job.JobID)
	}
	if got.Created == 0 || got.Created != job.Created {
		t.Fatalf("created = %d, job has %d", got.Created, job.Created)
	}
	if got.URL != job.URL || got.Artist != "TFNY" || got.ID != int64(1) {
		t.Fatalf("job = %+v", got)
	}
}

// TestJobKept checks a set job_id and created are left alone.
func TestJobKept(t *testing.T) {
	a := newRig(t, "")
	a.reply("complete", 1)

	job := a.job()
	job.JobID = "mine"
	job.Created = 1796280000

	_, err := a.client.Analyze(context.Background(), job)
	if err != nil {
		t.Fatal(err)
	}

	var got models.Job
	err = json.Unmarshal(a.fake.job, &got)
	if err != nil {
		t.Fatal(err)
	}

	if got.JobID != "mine" || got.Created != 1796280000 {
		t.Fatalf("job_id = %q created = %d", got.JobID, got.Created)
	}
}

// TestIDInteger checks a large integer id comes back exact.
func TestIDInteger(t *testing.T) {
	a := newRig(t, "")
	a.fake.report = []byte(`{"status":"complete","id":9007199254740993}`)

	res, err := a.client.Analyze(context.Background(), a.job())
	if err != nil {
		t.Fatal(err)
	}

	if res.ID != int64(9007199254740993) {
		t.Fatalf("id = %#v", res.ID)
	}
	if res.Status != models.StatusComplete {
		t.Fatalf("status = %q", res.Status)
	}
}

// TestIDString checks a string id comes back as a string.
func TestIDString(t *testing.T) {
	a := newRig(t, "")
	a.reply("complete", "track-7")

	res, err := a.client.Analyze(context.Background(), a.job())
	if err != nil {
		t.Fatal(err)
	}

	if res.ID != "track-7" {
		t.Fatalf("id = %#v", res.ID)
	}
}

// TestFailedReport checks a failed report is a result without an error.
func TestFailedReport(t *testing.T) {
	a := newRig(t, "")
	a.reply("failed", 1)

	res, err := a.client.Analyze(context.Background(), a.job())
	if err != nil {
		t.Fatal(err)
	}

	if res == nil || res.Status != models.StatusFailed {
		t.Fatalf("result = %+v", res)
	}
}

// TestStatusError checks the gRPC code of the server is kept.
func TestStatusError(t *testing.T) {
	a := newRig(t, "")
	a.fake.err = status.Error(codes.Unauthenticated, "no token")

	res, err := a.client.Analyze(context.Background(), a.job())
	if res != nil {
		t.Fatalf("result = %+v", res)
	}
	if status.Code(err) != codes.Unauthenticated {
		t.Fatalf("code = %v, err = %v", status.Code(err), err)
	}
}

// TestNoURL checks a nil job and a blank url never reach the server.
func TestNoURL(t *testing.T) {
	a := newRig(t, "")
	a.reply("complete", 1)

	_, err := a.client.Analyze(context.Background(), nil)
	if !errors.Is(err, ErrNoURL) {
		t.Fatalf("nil job: err = %v", err)
	}

	_, err = a.client.Analyze(context.Background(), &models.Job{URL: "  "})
	if !errors.Is(err, ErrNoURL) {
		t.Fatalf("blank url: err = %v", err)
	}

	if a.fake.seen() != 0 {
		t.Fatalf("the server got %d calls", a.fake.seen())
	}
}

// TestBigReport checks a report over the 4 MiB grpc default is accepted.
func TestBigReport(t *testing.T) {
	a := newRig(t, "")

	data, err := json.Marshal(map[string]any{
		"status":   "complete",
		"id":       1,
		"warnings": []string{strings.Repeat("x", 5<<20)},
	})
	if err != nil {
		t.Fatal(err)
	}
	a.fake.report = data

	res, err := a.client.Analyze(context.Background(), a.job())
	if err != nil {
		t.Fatal(err)
	}

	if len(res.Warnings) != 1 || len(res.Warnings[0]) != 5<<20 {
		t.Fatal("the big report was not read whole")
	}
}

// TestDeadline checks the deadline of the caller reaches the server.
func TestDeadline(t *testing.T) {
	a := newRig(t, "")
	a.reply("complete", 1)

	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()

	_, err := a.client.Analyze(ctx, a.job())
	if err != nil {
		t.Fatal(err)
	}

	if !a.fake.deadline {
		t.Fatal("the server context has no deadline")
	}
}

// TestUnreadableReport checks a report that is not JSON is an error.
func TestUnreadableReport(t *testing.T) {
	a := newRig(t, "")
	a.fake.report = []byte("not json")

	res, err := a.client.Analyze(context.Background(), a.job())
	if res != nil || err == nil {
		t.Fatalf("result = %+v, err = %v", res, err)
	}
	if !strings.HasPrefix(err.Error(), "air grpc:") {
		t.Fatalf("err = %v", err)
	}
}

// TestRecognition checks both report formats during a rolling upgrade.
func TestRecognition(t *testing.T) {
	for _, raw := range []string{
		`[{"matched":true,"provider":"acrcloud"},{"matched":true,"provider":"openai_lyrics","method":"lyrics_inference"}]`,
		`{"matched":true,"provider":"acrcloud","matches":[{"matched":true,"provider":"acrcloud"},{"matched":false},{"matched":true,"provider":"audd"}]}`,
	} {
		a := newRig(t, "")
		a.fake.report = []byte(`{"status":"complete","id":9007199254740993,"recognition":` + raw + `}`)
		r, err := a.client.Analyze(context.Background(), a.job())
		if err != nil || r.ID != int64(9007199254740993) || len(r.Recognition) != 2 || r.Recognition[0].Provider != "acrcloud" {
			t.Fatalf("report: %+v, err: %v", r, err)
		}
	}
}

// TestWaveformJob checks the standalone request and response over gRPC.
func TestWaveformJob(t *testing.T) {
	a := newRig(t, "")
	a.fake.report = []byte(`{"status":"complete","structure":[{"provider":"structure-math","start":0,"end":90.5,"label":"unknown"}]}`)
	job := client.NewStructureJob("track", 90.5, []byte{0, 127, 255})
	r, err := a.client.Analyze(t.Context(), job)
	if err != nil || len(r.Structure) != 1 || r.Structure[0].Provider != models.StructureMath {
		t.Fatalf("report: %+v %v", r, err)
	}
	var got models.Job
	if err := json.Unmarshal(a.fake.job, &got); err != nil || !got.WaveformOnly() || *got.Technical.Duration != 90.5 || !bytes.Equal(got.Waveform, job.Waveform) {
		t.Fatalf("job: %+v %v", got, err)
	}
}

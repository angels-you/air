package airgrpc

import (
	"context"
	"net"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	airgrpcserver "github.com/angels-you/air/internal/grpc"
	airnats "github.com/angels-you/air/internal/nats"
	"github.com/angels-you/air/models"
)

// e2eToken is the token the real server of the end-to-end tests expects.
const e2eToken = "e2e-secret"

// wait is how long a test waits for something that must happen.
const wait = 10 * time.Second

// pipe is the Pipeline of the real server: it records the delivery and
// answers a fixed report, or waits for its context when block is set.
type pipe struct {
	mu    sync.Mutex
	calls int
	job   *models.Job
	last  bool

	res   *models.Result
	block bool

	entered  chan struct{} // a blocking Process has started
	ctxEnded chan struct{} // the context of a blocking Process has ended
}

// Process records the delivery and answers.
func (a *pipe) Process(ctx context.Context, d *airnats.Delivery) *models.Result {
	a.mu.Lock()
	a.calls++
	a.job = d.Job
	a.last = d.Last
	res := a.res
	block := a.block
	a.mu.Unlock()

	if d.Progress != nil {
		d.Progress(models.Progress{Stage: "analyzing", Progress: 36})
		d.Progress(models.Progress{Stage: "aggregating", Progress: 85})
	}

	if block {
		a.entered <- struct{}{}
		<-ctx.Done()
		a.ctxEnded <- struct{}{}
	}

	return res
}

// updates collects progress events and can end the call on the first one.
type updates struct {
	got    []models.Progress
	cancel context.CancelFunc
}

// receive records one event from the client.
func (a *updates) receive(p models.Progress) {
	a.got = append(a.got, p)
	if a.cancel != nil {
		a.cancel()
	}
}

// TestE2EProgress verifies exact track IDs, ordered events and one final report.
func TestE2EProgress(t *testing.T) {
	a := newE2E(t, e2eToken)
	j := a.job()
	j.ID, j.JobID = int64(1900123456789012345), "report-1900123456789012345-v2"
	a.pipe.res = &models.Result{Status: models.StatusPartial, ID: j.ID, JobID: j.JobID}
	ctx, cancel := context.WithTimeout(t.Context(), wait)
	defer cancel()
	var events updates
	res, err := a.client.AnalyzeWithProgress(ctx, j, events.receive)
	if err != nil || res.Status != models.StatusPartial || res.JobID != j.JobID || res.ID != j.ID || a.pipe.seen() != 1 {
		t.Fatalf("report = %+v, err = %v", res, err)
	}
	if len(events.got) != 2 || events.got[0].Progress != 36 || events.got[1].Progress != 85 {
		t.Fatalf("events = %+v", events.got)
	}
	for _, p := range events.got {
		if p.ID != j.ID || p.JobID != j.JobID || p.Updated == 0 {
			t.Fatalf("identity = %+v", p)
		}
	}
}

// TestE2EProgressCancel proves that events arrive before completion and cancellation never resubmits.
func TestE2EProgressCancel(t *testing.T) {
	a := newE2E(t, e2eToken)
	a.pipe.block = true
	ctx, cancel := context.WithTimeout(t.Context(), wait)
	defer cancel()
	events := updates{cancel: cancel}
	_, err := a.client.AnalyzeWithProgress(ctx, a.job(), events.receive)
	if status.Code(err) != codes.Canceled || len(events.got) == 0 || a.pipe.seen() != 1 {
		t.Fatalf("events = %+v, calls = %d, err = %v", events.got, a.pipe.seen(), err)
	}
	select {
	case <-a.pipe.ctxEnded:
	case <-time.After(wait):
		t.Fatal("pipeline did not stop")
	}
}

// TestE2EProgressAuth rejects an invalid bearer token before processing.
func TestE2EProgressAuth(t *testing.T) {
	a := newE2E(t, "wrong")
	var events updates
	_, err := a.client.AnalyzeWithProgress(t.Context(), a.job(), events.receive)
	if status.Code(err) != codes.Unauthenticated || a.pipe.seen() != 0 || len(events.got) != 0 {
		t.Fatalf("calls = %d, err = %v", a.pipe.seen(), err)
	}
}

// seen is the number of deliveries the pipeline got.
func (a *pipe) seen() int {
	a.mu.Lock()
	defer a.mu.Unlock()

	return a.calls
}

// got is the job of the last delivery.
func (a *pipe) got() *models.Job {
	a.mu.Lock()
	defer a.mu.Unlock()

	return a.job
}

// e2e is the real server over a fake pipeline and the real client.
type e2e struct {
	t      *testing.T
	pipe   *pipe
	cancel context.CancelFunc
	done   chan struct{} // closed when Serve has returned
	client *Client
}

// newE2E starts the real server on 127.0.0.1:0 and dials it with token.
func newE2E(t *testing.T, token string) *e2e {
	t.Helper()

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}

	p := &pipe{
		res:      &models.Result{Status: models.StatusComplete, JobID: "r", ID: int64(1)},
		entered:  make(chan struct{}, 1),
		ctxEnded: make(chan struct{}, 1),
	}

	ctx, cancel := context.WithCancel(context.Background())
	a := &e2e{t: t, pipe: p, cancel: cancel, done: make(chan struct{})}

	srv := &airgrpcserver.Server{Pipeline: p, Token: e2eToken, Jobs: 2}
	go a.serve(ctx, srv, lis)

	a.client, err = Dial(lis.Addr().String(), false, token)
	if err != nil {
		t.Fatal(err)
	}

	t.Cleanup(a.stop)
	return a
}

// serve runs the server until its context ends, then closes done.
func (a *e2e) serve(ctx context.Context, srv *airgrpcserver.Server, lis net.Listener) {
	defer close(a.done)

	srv.Serve(ctx, lis, time.Second)
}

// stop closes the client and stops the server.
func (a *e2e) stop() {
	a.client.Close()
	a.cancel()

	select {
	case <-a.done:
	case <-time.After(wait):
	}
}

// job is a valid job without job_id and created.
func (a *e2e) job() *models.Job {
	return &models.Job{
		ID:      int64(7),
		UID:     42,
		URL:     "https://storage.example.com/song.flac",
		Artist:  "TFNY",
		Title:   "It's All Right",
		Options: models.Options{Profile: "basic", Summary: true, MaxCost: 0.05},
	}
}

// call makes a call that must end within wait.
func (a *e2e) call(j *models.Job) (*models.Result, error) {
	ctx, cancel := context.WithTimeout(context.Background(), wait)
	defer cancel()

	return a.client.Analyze(ctx, j)
}

// TestE2EJobAndReport checks the job reaches the pipeline as sent and the
// report comes back with the same status, job id and track id.
func TestE2EJobAndReport(t *testing.T) {
	a := newE2E(t, e2eToken)

	j := a.job()
	a.pipe.res = &models.Result{Status: models.StatusPartial, JobID: "report-1", ID: int64(7), UID: 42}

	res, err := a.call(j)
	if err != nil {
		t.Fatal(err)
	}

	got := a.pipe.got()
	if got == nil {
		t.Fatal("the pipeline got no job")
	}
	if got.URL != j.URL || got.Artist != "TFNY" || got.Title != "It's All Right" || got.UID != 42 {
		t.Fatalf("job = %+v", got)
	}
	if got.JobID == "" || got.JobID != j.JobID {
		t.Fatalf("job_id = %q, sent %q", got.JobID, j.JobID)
	}
	if got.Created == 0 || got.Created != j.Created {
		t.Fatalf("created = %d, sent %d", got.Created, j.Created)
	}
	if got.ID != int64(7) {
		t.Fatalf("id = %#v", got.ID)
	}
	if got.Options.Profile != "basic" || !got.Options.Summary || got.Options.MaxCost != 0.05 {
		t.Fatalf("options = %+v", got.Options)
	}
	if !a.pipe.last {
		t.Fatal("the delivery is not the last one")
	}

	if res.Status != models.StatusPartial || res.JobID != "report-1" || res.ID != int64(7) {
		t.Fatalf("report = %+v", res)
	}
}

// TestE2EBigID checks an integer track id above 2^53 stays exact in both
// directions.
func TestE2EBigID(t *testing.T) {
	a := newE2E(t, e2eToken)

	const big = int64(9007199254740993)

	j := a.job()
	j.ID = big
	a.pipe.res = &models.Result{Status: models.StatusComplete, JobID: "r", ID: big}

	res, err := a.call(j)
	if err != nil {
		t.Fatal(err)
	}

	if got := a.pipe.got().ID; got != big {
		t.Fatalf("job id = %#v", got)
	}
	if res.ID != big {
		t.Fatalf("report id = %#v", res.ID)
	}
}

// TestE2EStringID checks a string track id stays a string.
func TestE2EStringID(t *testing.T) {
	a := newE2E(t, e2eToken)

	j := a.job()
	j.ID = "track-9"
	a.pipe.res = &models.Result{Status: models.StatusComplete, JobID: "r", ID: "track-9"}

	res, err := a.call(j)
	if err != nil {
		t.Fatal(err)
	}

	if got := a.pipe.got().ID; got != "track-9" {
		t.Fatalf("job id = %#v", got)
	}
	if res.ID != "track-9" {
		t.Fatalf("report id = %#v", res.ID)
	}
}

// TestE2EFailedReport checks a failed report is a result: no error, and
// its error is intact.
func TestE2EFailedReport(t *testing.T) {
	a := newE2E(t, e2eToken)

	a.pipe.res = &models.Result{
		Status: models.StatusFailed,
		JobID:  "r",
		ID:     int64(7),
		Errors: []*models.ProviderError{{Code: "download_failed", Message: "the file is gone", Retryable: true}},
	}

	res, err := a.call(a.job())
	if err != nil {
		t.Fatalf("a failed report must not be an error: %v", err)
	}

	if res.Status != models.StatusFailed || len(res.Errors) != 1 {
		t.Fatalf("report = %+v", res)
	}

	e := res.Errors[0]
	if e.Code != "download_failed" || e.Message != "the file is gone" || !e.Retryable {
		t.Fatalf("error = %+v", e)
	}
}

// TestE2EWrongToken checks a wrong token is Unauthenticated and the
// pipeline is not called.
func TestE2EWrongToken(t *testing.T) {
	a := newE2E(t, "not-the-token")

	_, err := a.call(a.job())
	if status.Code(err) != codes.Unauthenticated {
		t.Fatalf("err = %v", err)
	}
	if a.pipe.seen() != 0 {
		t.Fatal("the pipeline was called")
	}
}

// TestE2EEmptyToken checks no token is Unauthenticated and the pipeline
// is not called.
func TestE2EEmptyToken(t *testing.T) {
	a := newE2E(t, "")

	_, err := a.call(a.job())
	if status.Code(err) != codes.Unauthenticated {
		t.Fatalf("err = %v", err)
	}
	if a.pipe.seen() != 0 {
		t.Fatal("the pipeline was called")
	}
}

// TestE2EDeadline checks a caller whose deadline passes while the job
// runs gets DeadlineExceeded and the context of the pipeline ends.
func TestE2EDeadline(t *testing.T) {
	a := newE2E(t, e2eToken)
	a.pipe.block = true

	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()

	_, err := a.client.Analyze(ctx, a.job())
	if status.Code(err) != codes.DeadlineExceeded {
		t.Fatalf("err = %v", err)
	}

	select {
	case <-a.pipe.ctxEnded:
	case <-time.After(wait):
		t.Fatal("the context of the pipeline did not end")
	}
}

// TestE2EBigReport checks a report above 4 MiB arrives whole.
func TestE2EBigReport(t *testing.T) {
	a := newE2E(t, e2eToken)

	big := strings.Repeat("w", 5<<20)
	a.pipe.res = &models.Result{Status: models.StatusComplete, JobID: "r", ID: int64(7), Warnings: []string{big}}

	res, err := a.call(a.job())
	if err != nil {
		t.Fatal(err)
	}

	if len(res.Warnings) != 1 || res.Warnings[0] != big {
		t.Fatalf("the report came back with %d warnings", len(res.Warnings))
	}
}

// TestE2EServerStops checks Serve returns once its context ends and a
// call after it fails with Unavailable.
func TestE2EServerStops(t *testing.T) {
	a := newE2E(t, e2eToken)

	_, err := a.call(a.job())
	if err != nil {
		t.Fatal(err)
	}

	a.cancel()

	select {
	case <-a.done:
	case <-time.After(wait):
		t.Fatal("Serve did not return")
	}

	_, err = a.call(a.job())
	if status.Code(err) != codes.Unavailable {
		t.Fatalf("err = %v", err)
	}
}

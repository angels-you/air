package grpc_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	ggrpc "google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"

	"github.com/angels-you/air/internal/grpc"
	airnats "github.com/angels-you/air/internal/nats"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/proto"
)

// token is the GRPC_TOKEN of the tests.
const token = "test-token-123"

// job is a valid job.
var job = []byte(`{"job_id":"j1","id":12345,"url":"https://storage.example.com/song.flac"}`)

// pipeline is a fake jobs.Pipeline: it records every delivery with its
// context and answers a report of Status. With Hold a job runs until its
// context ends (then Linger, like the cleanup of the job) or Release is
// closed.
type pipeline struct {
	Status  models.Status
	Hold    bool
	Linger  time.Duration
	Started chan *airnats.Delivery // gets every job that starts, when set
	Release chan struct{}

	mu        sync.Mutex
	jobs      []*airnats.Delivery
	deadlines []time.Time // of the context of each job; zero: none
	ended     []error     // the error of the context when each job returned
	returned  atomic.Int32
}

// Process records the delivery and answers its report.
func (a *pipeline) Process(ctx context.Context, d *airnats.Delivery) *models.Result {
	deadline, _ := ctx.Deadline()

	a.mu.Lock()
	a.jobs = append(a.jobs, d)
	a.deadlines = append(a.deadlines, deadline)
	a.mu.Unlock()

	if a.Started != nil {
		a.Started <- d
	}

	if a.Hold {
		a.wait(ctx)
	}

	a.mu.Lock()
	a.ended = append(a.ended, ctx.Err())
	a.mu.Unlock()

	res := a.report(d)
	a.returned.Add(1)

	return res
}

// wait holds a job until its context ends or the test releases it.
func (a *pipeline) wait(ctx context.Context) {
	select {
	case <-ctx.Done():
		time.Sleep(a.Linger)
	case <-a.Release:
	}
}

// report is the answer to d: a failed one says why.
func (a *pipeline) report(d *airnats.Delivery) *models.Result {
	res := &models.Result{
		SchemaVersion: models.SchemaVersion,
		JobID:         d.Job.JobID,
		ID:            d.Job.ID,
		Status:        a.Status,
		Warnings:      []string{},
		Errors:        []*models.ProviderError{},
	}

	if a.Status == models.StatusFailed {
		res.Errors = append(res.Errors, models.NewError(models.CodeInvalidJob, "url is required", false, nil))
	}

	return res
}

// delivery is the n-th delivery and the deadline of its context.
func (a *pipeline) delivery(n int) (*airnats.Delivery, time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()

	if n >= len(a.jobs) {
		return nil, time.Time{}
	}

	return a.jobs[n], a.deadlines[n]
}

// count is the number of jobs that started.
func (a *pipeline) count() int {
	a.mu.Lock()
	defer a.mu.Unlock()

	return len(a.jobs)
}

// end is the error of the context of the n-th job when it returned.
func (a *pipeline) end(n int) error {
	a.mu.Lock()
	defer a.mu.Unlock()

	if n >= len(a.ended) {
		return errors.New("the job has not returned")
	}

	return a.ended[n]
}

// waitReturned waits until n jobs returned, at most for limit.
func (a *pipeline) waitReturned(n int32, limit time.Duration) bool {
	until := time.Now().Add(limit)
	for a.returned.Load() < n {
		if time.Now().After(until) {
			return false
		}
		time.Sleep(10 * time.Millisecond)
	}

	return true
}

// call is the answer of a call made in the background.
type call struct {
	out *proto.Report
	err error
}

// bench is a server on 127.0.0.1 and a client of it.
type bench struct {
	t      *testing.T
	srv    *grpc.Server
	conn   *ggrpc.ClientConn
	api    proto.AirClient
	cancel context.CancelFunc
	done   chan struct{} // closed when Serve returned
	err    error         // of Serve
}

// newBench serves srv until the end of the test (or stop) and dials it.
func newBench(t *testing.T, srv *grpc.Server, shutdown time.Duration) *bench {
	t.Helper()

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	b := &bench{t: t, srv: srv, cancel: cancel, done: make(chan struct{})}
	go b.serve(ctx, lis, shutdown)

	b.conn, err = ggrpc.NewClient(lis.Addr().String(), ggrpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	b.api = proto.NewAirClient(b.conn)

	t.Cleanup(b.close)
	return b
}

// serve runs the server and keeps its error.
func (a *bench) serve(ctx context.Context, lis net.Listener, shutdown time.Duration) {
	a.err = a.srv.Serve(ctx, lis, shutdown)
	close(a.done)
}

// stop ends Serve and waits for it, at most for limit: its error, or
// false when it did not return.
func (a *bench) stop(limit time.Duration) (bool, error) {
	a.cancel()

	select {
	case <-a.done:
		return true, a.err
	case <-time.After(limit):
		return false, nil
	}
}

// close stops the server and the client at the end of a test.
func (a *bench) close() {
	ok, err := a.stop(10 * time.Second)
	switch {
	case !ok:
		a.t.Error("Serve did not return")
	case err != nil:
		a.t.Errorf("Serve: %v", err)
	}

	a.conn.Close()
}

// analyze calls Analyze with the token.
func (a *bench) analyze(ctx context.Context, data []byte) (*proto.Report, error) {
	return a.api.Analyze(a.authed(ctx), &proto.Job{Json: data})
}

// analyzeTo calls Analyze with the token in the background: the answer
// goes to answers.
func (a *bench) analyzeTo(ctx context.Context, data []byte, answers chan<- call) {
	out, err := a.analyze(ctx, data)
	answers <- call{out: out, err: err}
}

// authed is ctx with the bearer token.
func (a *bench) authed(ctx context.Context) context.Context {
	return metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+token)
}

// result reads a report.
func (a *bench) result(out *proto.Report) *models.Result {
	a.t.Helper()

	var res models.Result
	err := json.Unmarshal(out.GetJson(), &res)
	if err != nil {
		a.t.Fatalf("report %s: %v", out.GetJson(), err)
	}

	return &res
}

// TestAuth: no token, a wrong one, a token without Bearer: Unauthenticated,
// and the pipeline never runs.
func TestAuth(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, time.Second)
	ctx := context.Background()

	cases := map[string]context.Context{
		"no token":     ctx,
		"wrong token":  metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer wrong-token"),
		"no bearer":    metadata.AppendToOutgoingContext(ctx, "authorization", token),
		"empty bearer": metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "),
	}

	for name, cctx := range cases {
		_, err := b.api.Analyze(cctx, &proto.Job{Json: job})
		if status.Code(err) != codes.Unauthenticated {
			t.Errorf("%s: %v", name, err)
		}
	}

	if p.count() != 0 {
		t.Fatalf("the pipeline ran %d jobs", p.count())
	}

	// the right token passes
	_, err := b.analyze(ctx, job)
	if err != nil || p.count() != 1 {
		t.Fatalf("with the token: %v, %d jobs", err, p.count())
	}
}

// TestNoServerToken: a server without a token lets nothing through.
func TestNoServerToken(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete}
	b := newBench(t, &grpc.Server{Pipeline: p, Jobs: 1, JobTimeout: time.Minute}, time.Second)
	ctx := context.Background()

	for _, v := range []string{"Bearer ", "Bearer " + token, ""} {
		_, err := b.api.Analyze(metadata.AppendToOutgoingContext(ctx, "authorization", v), &proto.Job{Json: job})
		if status.Code(err) != codes.Unauthenticated {
			t.Errorf("%q: %v", v, err)
		}
	}

	if p.count() != 0 {
		t.Fatalf("the pipeline ran %d jobs", p.count())
	}
}

// TestInvalidJob: a job that is not json of models.Job is InvalidArgument
// and never reaches the pipeline.
func TestInvalidJob(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, time.Second)

	for _, data := range []string{"", "not json", "[]", `"job"`, `{"job_id":"j1","uid":"x"}`} {
		_, err := b.analyze(context.Background(), []byte(data))
		if status.Code(err) != codes.InvalidArgument {
			t.Errorf("%q: %v", data, err)
		}
	}

	if p.count() != 0 {
		t.Fatalf("the pipeline ran %d jobs", p.count())
	}
}

// TestReport: the report of a job and the delivery the pipeline got.
func TestReport(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, time.Second)

	out, err := b.analyze(context.Background(), job)
	if err != nil {
		t.Fatal(err)
	}

	res := b.result(out)
	if res.JobID != "j1" || res.Status != models.StatusComplete || res.ID != int64(12345) {
		t.Fatalf("report: %s", out.GetJson())
	}

	d, _ := p.delivery(0)
	switch {
	case d == nil:
		t.Fatal("no delivery")
	case d.Job.JobID != "j1" || d.Job.URL != "https://storage.example.com/song.flac" || d.Job.ID != int64(12345):
		t.Fatalf("job: %+v", d.Job)
	case !d.Job.Options.Summary || !d.Job.Options.Technical:
		t.Fatalf("the default options: %+v", d.Job.Options)
	case !bytes.Equal(d.Raw, job):
		t.Fatalf("raw: %s", d.Raw)
	case d.Attempt != 1 || !d.Last:
		t.Fatalf("attempt %d, last %v", d.Attempt, d.Last)
	case d.Progress != nil || d.Part != nil:
		t.Fatal("progress or parts are set")
	}
}

// TestFailedReport: an invalid but readable job runs; its failed report is
// the answer with an OK status.
func TestFailedReport(t *testing.T) {
	p := &pipeline{Status: models.StatusFailed}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, time.Second)

	out, err := b.analyze(context.Background(), []byte(`{"id":7}`))
	if err != nil {
		t.Fatal(err)
	}

	res := b.result(out)
	if res.Status != models.StatusFailed || len(res.Errors) != 1 || res.Errors[0].Code != models.CodeInvalidJob || p.count() != 1 {
		t.Fatalf("report: %s", out.GetJson())
	}
}

// TestExactID: a large integer id and a string id come back exact.
func TestExactID(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, time.Second)

	cases := []struct {
		job  string
		raw  string
		want any
	}{
		{job: `{"job_id":"j1","id":9007199254740993,"url":"https://s.example.com/a.flac"}`, raw: `"id":9007199254740993`, want: int64(9007199254740993)},
		{job: `{"job_id":"j2","id":"track-42","url":"https://s.example.com/a.flac"}`, raw: `"id":"track-42"`, want: "track-42"},
	}

	for n, tc := range cases {
		out, err := b.analyze(context.Background(), []byte(tc.job))
		if err != nil {
			t.Fatal(err)
		}

		d, _ := p.delivery(n)
		switch {
		case d == nil || d.Job.ID != tc.want:
			t.Errorf("the job id of the pipeline: %+v", d)
		case !bytes.Contains(out.GetJson(), []byte(tc.raw)):
			t.Errorf("report: %s, want %s", out.GetJson(), tc.raw)
		case b.result(out).ID != tc.want:
			t.Errorf("the report id: %v, want %v", b.result(out).ID, tc.want)
		}
	}
}

// TestSlots: with Jobs=1 a second call waits until the first ends.
func TestSlots(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete, Hold: true, Started: make(chan *airnats.Delivery, 2), Release: make(chan struct{})}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, time.Second)

	answers := make(chan call, 2)
	go b.analyzeTo(context.Background(), job, answers)
	<-p.Started

	go b.analyzeTo(context.Background(), job, answers)
	select {
	case <-p.Started:
		t.Fatal("a second job runs while the slot is taken")
	case <-time.After(300 * time.Millisecond):
	}

	close(p.Release)
	for range 2 {
		got := <-answers
		if got.err != nil {
			t.Fatal(got.err)
		}
	}

	if p.count() != 2 {
		t.Fatalf("jobs: %d", p.count())
	}
}

// TestCallerCancels: a caller that leaves ends the context of its job and
// the server still stops cleanly.
func TestCallerCancels(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete, Hold: true, Started: make(chan *airnats.Delivery, 1)}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, time.Second)

	ctx, cancel := context.WithCancel(context.Background())
	answers := make(chan call, 1)
	go b.analyzeTo(ctx, job, answers)
	<-p.Started

	cancel()
	got := <-answers
	if status.Code(got.err) != codes.Canceled {
		t.Fatalf("answer: %v", got.err)
	}

	if !p.waitReturned(1, 5*time.Second) {
		t.Fatal("the job did not end")
	}
	if !errors.Is(p.end(0), context.Canceled) {
		t.Fatalf("the context of the job: %v", p.end(0))
	}

	ok, err := b.stop(5 * time.Second)
	if !ok || err != nil {
		t.Fatalf("stop: %v %v", ok, err)
	}
}

// TestJobTimeout: the job runs under JobTimeout; its expiry alone is not
// an error: the report is the answer.
func TestJobTimeout(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: 2 * time.Minute}, time.Second)

	// a longer deadline of the caller: the job still gets JobTimeout
	ctx, cancel := context.WithTimeout(context.Background(), time.Hour)
	defer cancel()

	before := time.Now()
	_, err := b.analyze(ctx, job)
	if err != nil {
		t.Fatal(err)
	}

	_, deadline := p.delivery(0)
	if deadline.Before(before.Add(2*time.Minute)) || deadline.After(time.Now().Add(2*time.Minute)) {
		t.Fatalf("deadline in %v, want 2m", deadline.Sub(before))
	}

	// a job cut by JobTimeout: its report with an OK status
	cut := &pipeline{Status: models.StatusPartial, Hold: true}
	b = newBench(t, &grpc.Server{Pipeline: cut, Token: token, Jobs: 1, JobTimeout: 200 * time.Millisecond}, time.Second)

	out, err := b.analyze(context.Background(), job)
	if err != nil {
		t.Fatal(err)
	}
	if b.result(out).Status != models.StatusPartial || !errors.Is(cut.end(0), context.DeadlineExceeded) {
		t.Fatalf("report: %s, context: %v", out.GetJson(), cut.end(0))
	}
}

// TestShutdown: a call waiting for a slot gets Unavailable, the running
// job is cut after the shutdown time and Serve returns only after it has
// returned.
func TestShutdown(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete, Hold: true, Linger: 300 * time.Millisecond, Started: make(chan *airnats.Delivery, 2)}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, 100*time.Millisecond)

	running := make(chan call, 1)
	go b.analyzeTo(context.Background(), job, running)
	<-p.Started

	waiting := make(chan call, 1)
	go b.analyzeTo(context.Background(), job, waiting)
	time.Sleep(200 * time.Millisecond)

	ok, err := b.stop(10 * time.Second)
	switch {
	case !ok || err != nil:
		t.Fatalf("stop: %v %v", ok, err)
	case p.returned.Load() != 1:
		t.Fatal("Serve returned before the running job")
	case !errors.Is(p.end(0), context.Canceled):
		t.Fatalf("the context of the cut job: %v", p.end(0))
	case p.count() != 1:
		t.Fatalf("jobs: %d", p.count())
	}

	if got := <-waiting; status.Code(got.err) != codes.Unavailable {
		t.Fatalf("the waiting call: %v", got.err)
	}
	if got := <-running; got.err == nil {
		t.Fatal("the cut call has an answer")
	}

	// nothing is served any more
	_, err = b.analyze(context.Background(), job)
	if status.Code(err) != codes.Unavailable {
		t.Fatalf("a call after the stop: %v", err)
	}
}

// TestGracefulShutdown: a job that ends within the shutdown time is
// answered with its report.
func TestGracefulShutdown(t *testing.T) {
	p := &pipeline{Status: models.StatusComplete, Hold: true, Started: make(chan *airnats.Delivery, 1), Release: make(chan struct{})}
	b := newBench(t, &grpc.Server{Pipeline: p, Token: token, Jobs: 1, JobTimeout: time.Minute}, 5*time.Second)

	answers := make(chan call, 1)
	go b.analyzeTo(context.Background(), job, answers)
	<-p.Started

	b.cancel()
	time.Sleep(100 * time.Millisecond)
	close(p.Release)

	got := <-answers
	if got.err != nil || b.result(got.out).Status != models.StatusComplete {
		t.Fatalf("answer: %v", got.err)
	}

	ok, err := b.stop(5 * time.Second)
	if !ok || err != nil || p.end(0) != nil {
		t.Fatalf("stop: %v %v, context: %v", ok, err, p.end(0))
	}
}

// Package grpc is the gRPC transport of AIR (docs/grpc/spec.md): the Air
// service of proto/air.proto. One call is one job: the json of a
// models.Job in, the json of its models.Result out when the job has
// ended. AnalyzeWithProgress also sends events before that report.
// The job runs on this instance through the same pipeline as a
// NATS delivery; nothing is published to NATS and nothing is stored.
//
// A job that ran is answered with its report, a failed one too. A gRPC
// status means there is no report:
//
//	Unauthenticated   no token or a wrong one
//	InvalidArgument   the job is not json of models.Job
//	Canceled          the caller left before the end of the job
//	DeadlineExceeded  the deadline of the caller passed first
//	Unavailable       the server is stopping
//
// Every call needs the metadata "authorization: Bearer <GRPC_TOKEN>".
package grpc

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"log/slog"
	"net"
	"strings"
	"sync"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"

	airnats "github.com/angels-you/air/internal/nats"
	"github.com/angels-you/air/models"
	"github.com/angels-you/air/proto"
)

// Pipeline turns a job into its report (jobs.Pipeline).
type Pipeline interface {
	Process(ctx context.Context, d *airnats.Delivery) *models.Result
}

// Server is proto.AirServer over the pipeline. Serve runs it once.
type Server struct {
	proto.UnimplementedAirServer

	Pipeline        Pipeline
	Token           string        // GRPC_TOKEN; empty: no call is let through
	Jobs            int           // jobs at once; more wait for a slot
	JobTimeout      time.Duration // a whole job (REPORT_TIMEOUT)
	Log             *slog.Logger
	DisableProgress bool // PROGRESS_ENABLED=false still sends the report

	slots    chan struct{}  // a running job holds one
	stopping chan struct{}  // closed when the server stops: no job starts
	running  sync.WaitGroup // the calls inside Analyze
	mu       sync.Mutex     // closed, and running.Add against running.Wait
	closed   bool
	once     sync.Once
}

// maxJob is the largest job message in bytes: a job is small.
const maxJob = 1 << 20

// errStopping answers a call that comes or waits while the server stops.
var errStopping = status.Error(codes.Unavailable, "the server is stopping")

// Serve answers on lis until ctx ends. Then the calls that come or wait
// for a slot are refused (Unavailable), the running jobs get shutdown to
// end and are cut after it. It returns when every call has left Analyze,
// so the temp folders of their jobs are removed.
func (a *Server) Serve(ctx context.Context, lis net.Listener, shutdown time.Duration) error {
	a.init()

	g := grpc.NewServer(grpc.MaxRecvMsgSize(maxJob))
	proto.RegisterAirServer(g, a)

	errc := make(chan error, 1)
	go a.listen(g, lis, errc)

	var err error
	select {
	case err = <-errc:
	case <-ctx.Done():
	}

	a.halt()

	// the stop: graceful, then hard (the contexts of the calls end)
	stopped := make(chan struct{})
	go a.stop(g, stopped)

	t := time.NewTimer(shutdown)
	defer t.Stop()

	select {
	case <-stopped:
	case <-t.C:
		g.Stop()
		<-stopped
	}

	a.running.Wait()

	return err
}

// Analyze runs one job and answers its report whatever its status; a
// status only when there is no report (see the package comment).
func (a *Server) Analyze(ctx context.Context, in *proto.Job) (*proto.Report, error) {
	return a.analyze(ctx, in, nil)
}

// AnalyzeWithProgress runs the same job once and ends the stream with its report.
func (a *Server) AnalyzeWithProgress(in *proto.Job, stream proto.Air_AnalyzeWithProgressServer) error {
	report, err := a.analyze(stream.Context(), in, stream)
	if err != nil {
		return err
	}
	return stream.Send(&proto.Event{Value: &proto.Event_Report{Report: report}})
}

// analyze authenticates both methods before decoding a job or taking a slot.
func (a *Server) analyze(ctx context.Context, in *proto.Job, stream proto.Air_AnalyzeWithProgressServer) (*proto.Report, error) {
	a.init()

	if err := a.auth(ctx); err != nil {
		return nil, err
	}

	if !a.enter() {
		return nil, errStopping
	}
	defer a.running.Done()

	// a readable job is run even when invalid: the pipeline validates it
	// and its failed report is the answer
	var j models.Job
	err := json.Unmarshal(in.GetJson(), &j)
	if err != nil {
		a.Log.Warn("grpc: unreadable job", "bytes", len(in.GetJson()))
		return nil, status.Error(codes.InvalidArgument, "the job is not json of models.Job: "+err.Error())
	}

	err = a.acquire(ctx)
	if err != nil {
		return nil, err
	}
	defer a.release()

	res := a.process(ctx, &j, in.GetJson(), stream)

	// the caller left or its deadline passed: nobody reads the report
	if cerr := ctx.Err(); cerr != nil {
		a.Log.Info("grpc: the call ended before its job", "job_id", j.JobID, "error", cerr.Error())
		return nil, status.FromContextError(cerr).Err()
	}

	data, err := json.Marshal(res)
	if err != nil {
		a.Log.Error("grpc: report json", "job_id", j.JobID, "error", err.Error())
		return nil, status.Error(codes.Internal, "the report cannot be encoded")
	}

	return &proto.Report{Json: data}, nil
}

// init prepares the server once.
func (a *Server) init() {
	a.once.Do(a.setup)
}

// setup makes the state of the server and fills the unset settings.
func (a *Server) setup() {
	a.slots = make(chan struct{}, max(a.Jobs, 1))
	a.stopping = make(chan struct{})

	if a.Log == nil {
		a.Log = slog.New(slog.DiscardHandler)
	}
	if a.JobTimeout <= 0 {
		a.JobTimeout = 15 * time.Minute
	}
}

// listen runs the gRPC server into errc.
func (a *Server) listen(g *grpc.Server, lis net.Listener, errc chan<- error) {
	errc <- g.Serve(lis)
}

// stop runs GracefulStop and signals its end.
func (a *Server) stop(g *grpc.Server, stopped chan<- struct{}) {
	g.GracefulStop()
	close(stopped)
}

// halt refuses the calls from now on and wakes the ones waiting for a slot.
func (a *Server) halt() {
	a.mu.Lock()
	defer a.mu.Unlock()

	if !a.closed {
		a.closed = true
		close(a.stopping)
	}
}

// enter counts a call in; false when the server is stopping.
func (a *Server) enter() bool {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.closed {
		return false
	}

	a.running.Add(1)
	return true
}

// acquire takes a job slot; the status of the call when the caller left
// or the server stops first.
func (a *Server) acquire(ctx context.Context) error {
	select {
	case a.slots <- struct{}{}:
	case <-ctx.Done():
		return status.FromContextError(ctx.Err()).Err()
	case <-a.stopping:
		return errStopping
	}

	// a stop at the same moment wins: no job starts once the server stops
	select {
	case <-a.stopping:
		a.release()
		return errStopping
	default:
		return nil
	}
}

// release frees a job slot.
func (a *Server) release() {
	<-a.slots
}

// process runs one delivery under JobTimeout, without NATS or report parts.
func (a *Server) process(ctx context.Context, j *models.Job, raw []byte, stream proto.Air_AnalyzeWithProgressServer) *models.Result {
	ctx, cancel := context.WithTimeout(ctx, a.JobTimeout)
	defer cancel()

	d := &airnats.Delivery{
		Job:     j,
		Raw:     raw,
		Attempt: 1,
		Last:    true,
	}
	if stream != nil && !a.DisableProgress {
		writer := &progressWriter{job: j, stream: stream, cancel: cancel}
		d.Progress = writer.send
	}

	return a.Pipeline.Process(ctx, d)
}

// progressWriter receives serialized callbacks from jobs.progress until Process returns.
type progressWriter struct {
	job    *models.Job
	stream proto.Air_AnalyzeWithProgressServer
	cancel context.CancelFunc
}

// send attaches the same identity and timestamp as a Core NATS event.
func (a *progressWriter) send(p models.Progress) {
	p.JobID, p.ID, p.Updated = a.job.JobID, a.job.ID, time.Now().Unix()
	data, err := json.Marshal(p)
	if err != nil {
		return
	}
	if err = a.stream.Send(&proto.Event{Value: &proto.Event_Progress{Progress: data}}); err != nil {
		a.cancel()
	}
}

// auth lets a call through with the bearer token, compared in constant
// time; an empty Token lets nothing through.
func (a *Server) auth(ctx context.Context) error {
	if a.Token != "" {
		md, _ := metadata.FromIncomingContext(ctx)
		for _, v := range md.Get("authorization") {
			token, ok := strings.CutPrefix(v, "Bearer ")
			if ok && subtle.ConstantTimeCompare([]byte(strings.TrimSpace(token)), []byte(a.Token)) == 1 {
				return nil
			}
		}
	}

	a.Log.Warn("grpc: unauthenticated call", "peer", a.remote(ctx))
	return status.Error(codes.Unauthenticated, "a valid bearer token is required")
}

// remote is the address of the caller, empty when unknown.
func (a *Server) remote(ctx context.Context) string {
	p, ok := peer.FromContext(ctx)
	if !ok || p.Addr == nil {
		return ""
	}

	return p.Addr.String()
}

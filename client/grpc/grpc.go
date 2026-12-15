// Package airgrpc is the Go client of AIR over gRPC. One connection is
// reused by every call; one call is one job, answered with the whole
// report when the job has ended.
//
//	c, err := airgrpc.Dial("air:9090", false, os.Getenv("GRPC_TOKEN"))
//	if err != nil {
//		return err
//	}
//	defer c.Close()
//
//	job := client.NewJob(12345, "https://storage.example.com/song.flac")
//	res, err := c.Analyze(ctx, job)
//
// A job that ran is always answered with its report, a failed one too:
// res.Status tells complete, partial or failed and res.Errors say why. An
// error means there is no report: it is the gRPC error of the call, so
// status.Code(err) tells Unauthenticated, InvalidArgument, Canceled,
// DeadlineExceeded or Unavailable; ErrNoURL is a job that was not sent.
package airgrpc

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/nats-io/nuid"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"

	"github.com/angels-you/air/models"
	"github.com/angels-you/air/proto"
)

// maxReport is the largest report the client accepts by default, bytes.
const maxReport = 64 << 20

// ErrNoURL is a job without an audio url: nothing is sent.
var ErrNoURL = errors.New("air grpc: the job has no url")

// Client calls one AIR over gRPC. Safe for concurrent use.
type Client struct {
	conn  *grpc.ClientConn
	api   proto.AirClient
	token string
}

// Dial connects to addr "host:port"; tls false for an AIR in the same
// network, true behind a TLS proxy. token is GRPC_TOKEN of the service.
// The client accepts reports up to 64 MiB; opts can override it.
func Dial(addr string, tls bool, token string, opts ...grpc.DialOption) (*Client, error) {
	creds := insecure.NewCredentials()
	if tls {
		creds = credentials.NewTLS(nil)
	}

	all := []grpc.DialOption{
		grpc.WithTransportCredentials(creds),
		grpc.WithDefaultCallOptions(grpc.MaxCallRecvMsgSize(maxReport)),
	}
	all = append(all, opts...)

	conn, err := grpc.NewClient(addr, all...)
	if err != nil {
		return nil, err
	}

	return &Client{conn: conn, api: proto.NewAirClient(conn), token: token}, nil
}

// Close closes the connection.
func (a *Client) Close() error {
	return a.conn.Close()
}

// Analyze runs a job and returns its report. An empty job_id and created
// are filled in the job. Recognition lists every candidate by provider
// and method. A failed report still returns a result.
func (a *Client) Analyze(ctx context.Context, job *models.Job) (*models.Result, error) {
	if job == nil || strings.TrimSpace(job.URL) == "" {
		return nil, ErrNoURL
	}

	if job.JobID == "" {
		job.JobID = nuid.Next()
	}
	if job.Created == 0 {
		job.Created = time.Now().Unix()
	}

	data, err := json.Marshal(job)
	if err != nil {
		return nil, fmt.Errorf("air grpc: job json: %w", err)
	}

	if a.token != "" {
		ctx = metadata.AppendToOutgoingContext(ctx, "authorization", "Bearer "+a.token)
	}

	out, err := a.api.Analyze(ctx, &proto.Job{Json: data})
	if err != nil {
		return nil, err
	}

	var res models.Result
	err = json.Unmarshal(out.GetJson(), &res)
	if err != nil {
		return nil, fmt.Errorf("air grpc: unreadable report: %w", err)
	}

	return &res, nil
}

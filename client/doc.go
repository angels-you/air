// Package client holds the Go clients of AIR, one per transport, both in
// the types of github.com/angels-you/air/models.
//
//	client/nats   NATS JetStream (package airnats): send a job and forget
//	              it, the report comes in parts to the Subscribe* handlers,
//	              the queue survives a restart of AIR
//	client/grpc   gRPC (package airgrpc): one call is one job, the whole
//	              report in one response, token required
//
// NewJob makes a job for either of them.
package client

package config

import "errors"

// GRPC is the gRPC server (internal/grpc): one call is one job, answered
// with its whole report. Off unless Port is set; every call needs Token.
type GRPC struct {
	Port  int    `env:"PORT"`  // 0: no gRPC
	Token string `env:"TOKEN"` // the bearer token of every call; required with Port
	Jobs  int    `env:"JOBS"`  // jobs of gRPC at once; more wait
}

// Enabled reports a gRPC server: GRPC_PORT is set.
func (a *GRPC) Enabled() bool {
	return a.Port > 0
}

// defaults of the gRPC keys: no server.
func (a *GRPC) defaults() {
	a.Port = 0
	a.Token = ""
	a.Jobs = 2
}

// validate checks the gRPC keys; health and page are HEALTH_PORT and PORT.
func (a *GRPC) validate(health, page int) (errs []error) {
	switch {
	case a.Port < 0 || a.Port > 65535:
		errs = append(errs, errors.New("config: GRPC_PORT must be 1..65535, or empty for no gRPC"))
	case a.Port > 0 && (a.Port == health || a.Port == page):
		errs = append(errs, errors.New("config: GRPC_PORT must differ from HEALTH_PORT and PORT"))
	}

	if a.Enabled() && a.Token == "" {
		errs = append(errs, errors.New("config: GRPC_TOKEN is required when GRPC_PORT is set"))
	}

	if a.Jobs < 1 {
		errs = append(errs, errors.New("config: GRPC_JOBS must be at least 1"))
	}

	return
}

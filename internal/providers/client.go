package providers

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/angels-you/air/internal/security"
	"github.com/angels-you/air/models"
)

// HTTPObserver receives the http events of the providers (metrics).
type HTTPObserver interface {
	Request(provider string, status int)
	Retried(provider string)
}

// Client is the http side of one provider: its rate limit, retries with
// exponential backoff and full jitter, Retry-After, and the rule that a
// billable request is never sent again after an ambiguous failure unless
// it is safe (a GET, a free local call, or a vendor idempotency key).
type Client struct {
	Provider string
	HTTP     *http.Client
	Limiter  *Limiter
	Observer HTTPObserver

	Attempts int           // tries of one call, at least 1
	Backoff  time.Duration // the first delay, doubled every retry
	MaxDelay time.Duration // the longest delay, Retry-After included
	MaxBody  int64         // bytes of a response read, 0: 32 MB
}

// NewClient is a client with a pooled transport. local clients dial
// private addresses only; api clients public addresses only (unless
// insecure, for tests with mock servers).
func NewClient(provider string, attempts int, local, insecure bool) *Client {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.Proxy = nil
	t.MaxIdleConnsPerHost = 8
	t.ResponseHeaderTimeout = 0 // bound by the context

	dialer := &net.Dialer{Timeout: 15 * time.Second, KeepAlive: 30 * time.Second}
	switch {
	case insecure:
	case local:
		dialer.Control = security.PrivateOnly
	default:
		dialer.Control = security.PublicOnly
	}
	t.DialContext = dialer.DialContext

	c := &http.Client{Transport: t}
	if local {
		c.CheckRedirect = func(*http.Request, []*http.Request) error { return errors.New("redirects are refused") }
	}

	return &Client{
		Provider: provider,
		HTTP:     c,
		Limiter:  &Limiter{},
		Attempts: max(attempts, 1),
		Backoff:  time.Second,
		MaxDelay: 30 * time.Second,
	}
}

// Call is one logical request.
type Call struct {
	// Build makes the request for every attempt (a body is read once)
	Build func(ctx context.Context) (*http.Request, error)

	// Safe: the request may be sent again after an ambiguous failure
	Safe bool

	// Classify maps an answer that is not 2xx; nil uses Status
	Classify func(status int, body []byte) *models.ProviderError
}

// Response is a successful answer.
type Response struct {
	Status   int
	Header   http.Header
	Body     []byte
	Attempts int
}

// Do sends the call until it succeeds, fails for good or ctx ends.
func (a *Client) Do(ctx context.Context, call Call) (*Response, *models.ProviderError) {
	attempts := max(a.Attempts, 1)

	var last *models.ProviderError
	for n := 1; n <= attempts; n++ {
		resp, delay, err := a.once(ctx, call)
		if err == nil {
			resp.Attempts = n
			return resp, nil
		}
		last = err

		if !err.Retryable || n == attempts {
			return nil, err
		}

		if delay <= 0 {
			delay = a.backoff(n)
		}

		if a.sleep(ctx, delay) != nil {
			return nil, last
		}

		if a.Observer != nil {
			a.Observer.Retried(a.Provider)
		}
	}

	return nil, last
}

// once sends one attempt.
func (a *Client) once(ctx context.Context, call Call) (*Response, time.Duration, *models.ProviderError) {
	release, err := a.Limiter.Acquire(ctx)
	if err != nil {
		return nil, 0, a.ended(ctx)
	}
	defer release()

	req, err := call.Build(ctx)
	if err != nil {
		return nil, 0, models.AsError(err)
	}

	resp, err := a.HTTP.Do(req)
	if err != nil {
		return nil, 0, a.failed(ctx, call, err)
	}
	defer resp.Body.Close()

	if a.Observer != nil {
		a.Observer.Request(a.Provider, resp.StatusCode)
	}

	limit := a.MaxBody
	if limit <= 0 {
		limit = 32 << 20
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, limit))
	if err != nil {
		return nil, 0, a.failed(ctx, call, err)
	}

	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		return &Response{Status: resp.StatusCode, Header: resp.Header, Body: body}, 0, nil
	}

	classify := call.Classify
	if classify == nil {
		classify = Status
	}

	e := classify(resp.StatusCode, body)
	if e == nil {
		e = Status(resp.StatusCode, body)
	}

	// 500 and 504 may come after the work was done (and billed)
	if e.Retryable && !call.Safe && (resp.StatusCode == http.StatusInternalServerError || resp.StatusCode == http.StatusGatewayTimeout) {
		e = models.NewError(models.CodeAmbiguousRequest, fmt.Sprintf("http %d: the provider may have processed the request", resp.StatusCode), false, nil)
	}

	return nil, a.RetryAfter(resp.Header.Get("Retry-After")), e
}

// Status is the default mapping of an http status.
func Status(status int, body []byte) *models.ProviderError {
	message := fmt.Sprintf("http %d", status)

	switch status {
	case http.StatusUnauthorized:
		return models.NewError(models.CodeInvalidCredentials, message, false, nil)
	case http.StatusPaymentRequired:
		return models.NewError(models.CodeInsufficientCredits, message, false, nil)
	case http.StatusForbidden:
		return models.NewError(models.CodeForbidden, message, false, nil)
	case http.StatusRequestEntityTooLarge:
		return models.NewError(models.CodeFileTooLarge, message, false, nil)
	case http.StatusUnsupportedMediaType:
		return models.NewError(models.CodeUnsupportedFormat, message, false, nil)
	case http.StatusTooManyRequests:
		return models.NewError(models.CodeRateLimited, message, true, nil)
	case http.StatusRequestTimeout:
		return models.NewError(models.CodeProviderUnavailable, message, true, nil)
	}

	switch {
	case status >= 500:
		return models.NewError(models.CodeProviderUnavailable, message, true, nil)
	case status >= 400:
		return models.NewError(models.CodeProviderError, message, false, nil)
	}

	return models.NewError(models.CodeBadResponse, message, false, nil)
}

// failed maps a transport error: a dial failure never reached the
// provider; anything after the request was sent is ambiguous for an
// unsafe call.
func (a *Client) failed(ctx context.Context, call Call, err error) *models.ProviderError {
	err = security.RedactError(err)

	var op *net.OpError
	notSent := errors.As(err, &op) && op.Op == "dial"

	switch {
	case ctx.Err() != nil && !call.Safe && !notSent:
		return models.NewError(models.CodeAmbiguousRequest, "timed out after the request was sent", false, err)
	case ctx.Err() != nil:
		return a.ended(ctx)
	case notSent:
		return models.NewError(models.CodeProviderUnavailable, "cannot connect", true, err)
	case !call.Safe:
		return models.NewError(models.CodeAmbiguousRequest, "the connection failed after the request was sent", false, err)
	}

	return models.NewError(models.CodeProviderUnavailable, "request failed", true, err)
}

// ended is the error of a finished ctx.
func (a *Client) ended(ctx context.Context) *models.ProviderError {
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return models.NewError(models.CodeTimeout, "provider timeout", true, ctx.Err())
	}

	return models.NewError(models.CodeCancelled, "cancelled", true, ctx.Err())
}

// backoff is Backoff × 2^(n−1), at most MaxDelay, with full jitter over
// its upper half.
func (a *Client) backoff(n int) time.Duration {
	base := a.Backoff
	if base <= 0 {
		base = time.Second
	}

	d := base
	for i := 1; i < n && d < a.maxDelay(); i++ {
		d *= 2
	}
	d = min(d, a.maxDelay())

	half := d / 2
	return half + rand.N(half+1)
}

// maxDelay is MaxDelay or 30 seconds.
func (a *Client) maxDelay() time.Duration {
	if a.MaxDelay <= 0 {
		return 30 * time.Second
	}

	return a.MaxDelay
}

// RetryAfter parses seconds or an http date, at most MaxDelay.
func (a *Client) RetryAfter(value string) time.Duration {
	if value == "" {
		return 0
	}

	var d time.Duration
	secs, err := strconv.Atoi(value)
	if err == nil {
		d = time.Duration(secs) * time.Second
	} else {
		at, perr := http.ParseTime(value)
		if perr != nil {
			return 0
		}
		d = time.Until(at)
	}

	return max(0, min(d, a.maxDelay()))
}

// sleep waits d unless the deadline comes first.
func (a *Client) sleep(ctx context.Context, d time.Duration) error {
	deadline, ok := ctx.Deadline()
	if ok && time.Until(deadline) < d {
		return context.DeadlineExceeded
	}

	t := time.NewTimer(d)
	defer t.Stop()

	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Limiter bounds the requests of one provider across every job of this
// instance: PerMinute starts a minute, evenly spaced, and Concurrent in
// flight. Zero is no limit.
type Limiter struct {
	PerMinute  int
	Concurrent int

	once sync.Once
	mu   sync.Mutex
	next time.Time
	sem  chan struct{}
}

// Acquire waits for a slot.
func (a *Limiter) Acquire(ctx context.Context) (func(), error) {
	if a == nil {
		return func() {}, nil
	}

	a.once.Do(func() {
		if a.Concurrent > 0 {
			a.sem = make(chan struct{}, a.Concurrent)
		}
	})

	if a.sem != nil {
		select {
		case a.sem <- struct{}{}:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}

	release := func() {
		if a.sem != nil {
			<-a.sem
		}
	}

	wait := a.reserve()
	if wait <= 0 {
		return release, nil
	}

	t := time.NewTimer(wait)
	defer t.Stop()

	select {
	case <-t.C:
		return release, nil
	case <-ctx.Done():
		release()
		return nil, ctx.Err()
	}
}

// reserve takes the next start; the wait until it.
func (a *Limiter) reserve() time.Duration {
	if a.PerMinute <= 0 {
		return 0
	}

	a.mu.Lock()
	defer a.mu.Unlock()

	now := time.Now()
	start := a.next
	if start.Before(now) {
		start = now
	}
	a.next = start.Add(time.Minute / time.Duration(a.PerMinute))

	return start.Sub(now)
}

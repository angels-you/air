// Package downloader streams the presigned url of a job to a local file,
// once per job, with SSRF protection: https only (http only in
// development), allowed storage hosts only, every resolved address and
// every redirect checked, at most 3 redirects, a hard size limit. Errors
// never hold the url query (the presigned signature).
package downloader

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/angels-you/air/internal/security"
	"github.com/angels-you/air/models"
)

// Downloader is safe for concurrent use.
type Downloader struct {
	UserAgent     string
	MaxSize       int64    // bytes, 0: no limit
	AllowedHosts  []string // hosts or parent domains; empty: any public host
	AllowInsecure bool     // http and private addresses: development and tests only

	once   sync.Once
	client *http.Client
}

// Info is the written file.
type Info struct {
	Size        int64
	SHA256      string
	ContentType string
	Elapsed     time.Duration
}

// Download writes the body of rawURL into dst and hashes it on the way;
// a failed download leaves no file.
func (a *Downloader) Download(ctx context.Context, rawURL, dst string) (info Info, err error) {
	started := time.Now()
	defer func() { info.Elapsed = time.Since(started) }()

	u, perr := url.Parse(rawURL)
	if perr != nil {
		return info, models.NewError(models.CodeInvalidJob, "source url is not valid", false, nil)
	}

	err = a.Check(u)
	if err != nil {
		return
	}

	req, rerr := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if rerr != nil {
		return info, models.NewError(models.CodeInvalidJob, "source url is not valid", false, nil)
	}
	req.Header.Set("User-Agent", a.UserAgent)

	resp, rerr := a.httpClient().Do(req)
	if rerr != nil {
		return info, a.failed(ctx, rerr)
	}
	defer resp.Body.Close()

	err = a.status(resp)
	if err != nil {
		return
	}

	if a.MaxSize > 0 && resp.ContentLength > a.MaxSize {
		return info, a.tooLarge()
	}
	info.ContentType = resp.Header.Get("Content-Type")

	// created only by us, never an existing file
	f, ferr := os.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if ferr != nil {
		return info, models.NewError(models.CodeInternal, "cannot create the source file", true, ferr)
	}
	defer a.discard(f, dst, &err)

	var body io.Reader = resp.Body
	if a.MaxSize > 0 {
		body = io.LimitReader(resp.Body, a.MaxSize+1)
	}

	// to disk and hashed at once: never held in memory
	h := sha256.New()
	n, cerr := io.Copy(io.MultiWriter(f, h), body)
	if cerr != nil {
		return info, a.failed(ctx, cerr)
	}

	switch {
	case a.MaxSize > 0 && n > a.MaxSize:
		return info, a.tooLarge()
	case n == 0:
		return info, models.NewError(models.CodeInvalidAudio, "source is empty", false, nil)
	case resp.ContentLength > 0 && n != resp.ContentLength:
		return info, models.NewError(models.CodeSourceUnavailable, "source download is incomplete", true, nil)
	}

	serr := f.Sync()
	if serr != nil {
		return info, models.NewError(models.CodeInternal, "cannot write the source file", true, serr)
	}

	info.Size = n
	info.SHA256 = hex.EncodeToString(h.Sum(nil))
	return info, nil
}

// Check applies the scheme and host rules to the first url and every
// redirect: no file://, ftp:// or other schemes, no credentials, no
// literal private address, only allowed hosts.
func (a *Downloader) Check(u *url.URL) error {
	insecureHTTP := a.AllowInsecure && u.Scheme == "http"
	ip := net.ParseIP(u.Hostname())

	switch {
	case u.Host == "":
		return a.notAllowed("empty host")
	case u.User != nil:
		return a.notAllowed("credentials in the url")
	case u.Scheme != "https" && !insecureHTTP:
		return a.notAllowed("scheme " + u.Scheme)
	case ip != nil && !a.AllowInsecure && !security.PublicIP(ip):
		return a.notAllowed("private address")
	case !security.HostAllowed(u.Hostname(), a.AllowedHosts):
		return a.notAllowed("host " + u.Hostname())
	}

	return nil
}

// httpClient is the single client of the downloader.
func (a *Downloader) httpClient() *http.Client {
	a.once.Do(a.build)
	return a.client
}

// build: no proxy, every connection checked after the dns lookup, every
// redirect checked.
func (a *Downloader) build() {
	dialer := &net.Dialer{Timeout: 15 * time.Second}
	if !a.AllowInsecure {
		dialer.Control = security.PublicOnly
	}

	transport := &http.Transport{
		Proxy:                 nil,
		DialContext:           dialer.DialContext,
		TLSHandshakeTimeout:   15 * time.Second,
		ResponseHeaderTimeout: 60 * time.Second,
		MaxIdleConns:          4,
		IdleConnTimeout:       30 * time.Second,
		ForceAttemptHTTP2:     true,
	}

	a.client = &http.Client{Transport: transport, CheckRedirect: a.redirect}
}

// redirect allows at most 3 hops, each by the rules of the first url.
func (a *Downloader) redirect(req *http.Request, via []*http.Request) error {
	if len(via) >= 3 {
		return a.notAllowed("too many redirects")
	}

	return a.Check(req.URL)
}

// status maps the response code.
func (a *Downloader) status(resp *http.Response) error {
	switch resp.StatusCode {
	case http.StatusOK:
		return nil
	case http.StatusForbidden, http.StatusBadRequest:

		// s3 answers 403 or 400 with "Request has expired" for an old signature
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		if strings.Contains(strings.ToLower(string(body)), "expire") {
			return models.NewError(models.CodeSourceExpired, "source url expired", false, nil)
		}

		return models.NewError(models.CodeSourceUnavailable, fmt.Sprintf("source access denied: http %d", resp.StatusCode), false, nil)
	case http.StatusNotFound, http.StatusGone:
		return models.NewError(models.CodeSourceUnavailable, fmt.Sprintf("source not found: http %d", resp.StatusCode), false, nil)
	}

	return models.NewError(models.CodeSourceUnavailable, fmt.Sprintf("source download: http %d", resp.StatusCode), true, nil)
}

// failed maps a request or body error.
func (a *Downloader) failed(ctx context.Context, err error) error {
	err = security.RedactError(err)

	switch {
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		return models.NewError(models.CodeDownloadTimeout, "source download timed out", true, err)
	case ctx.Err() != nil:
		return models.NewError(models.CodeCancelled, "source download cancelled", true, err)
	case errors.Is(err, security.ErrPrivateAddress):
		return models.NewError(models.CodeSourceNotAllowed, "source url is not allowed: private address", false, err)
	}

	var typed *models.ProviderError
	if errors.As(err, &typed) {
		return models.NewError(typed.Code, typed.Message, typed.Retryable, err)
	}

	return models.NewError(models.CodeSourceUnavailable, "source download failed", true, err)
}

// tooLarge is a file over MaxSize.
func (a *Downloader) tooLarge() error {
	return models.NewError(models.CodeFileTooLarge, fmt.Sprintf("source is bigger than %d bytes", a.MaxSize), false, nil)
}

// notAllowed is a source_not_allowed error.
func (a *Downloader) notAllowed(why string) error {
	return models.NewError(models.CodeSourceNotAllowed, "source url is not allowed: "+why, false, nil)
}

// discard closes the file and removes it when the download failed.
func (a *Downloader) discard(f *os.File, name string, err *error) {
	f.Close()

	if *err != nil {
		os.Remove(name)
	}
}

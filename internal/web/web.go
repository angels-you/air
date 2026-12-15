// Package web is the check page of AIR: one embedded html page where a
// person drops a track, AIR runs the same pipeline as a NATS job on it
// (plan, budget, providers, summary) and shows the whole
// report: technical, music, summary, lyrics, similar artists and tracks,
// providers and cost, with the full JSON on demand.
//
// It runs only when PORT is set, optionally behind a password (PASS). It
// is not the job API: reports stay in memory for an hour, nothing is
// published to NATS, and the audio is deleted when its check ends.
//
//	GET    /                    the page (static, embedded)
//	GET    /api/session         {"auth": bool, "ok": bool}
//	GET    /api/info            env, version, profiles, enabled providers
//	POST   /api/login           {"password": "..."}
//	POST   /api/logout
//	POST   /api/checks          multipart "file" (+ "profile") → {"id": "..."}
//	GET    /api/checks          recent checks, newest first
//	GET    /api/checks/{id}     one check with its report
//	DELETE /api/checks/{id}     cancels a running check
//
// Every state changing call needs the header X-AIR-Request: 1, which a
// cross site form cannot send (with the SameSite=Strict cookie: no CSRF).
package web

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"mime/multipart"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/angels-you/air/internal/downloader"
	"github.com/angels-you/air/models"
)

//go:embed static
var files embed.FS

// Pipeline runs a job on an uploaded file (jobs.Pipeline).
type Pipeline interface {
	ProcessFile(ctx context.Context, j *models.Job, path string, info downloader.Info, progress func(models.Progress)) *models.Result
}

// Info is what the page shows about the instance (no secrets).
type Info struct {
	Env       string   `json:"env"`
	Version   string   `json:"version"`
	Profile   string   `json:"profile"`  // the default profile
	Profiles  []string `json:"profiles"` // the profiles a check may pick
	Providers []string `json:"providers"`
}

// Server is the check page.
type Server struct {
	Pipeline   Pipeline
	TempDir    string        // uploads go to TempDir/job-web-*, removed when the check ends
	MaxSize    int64         // bytes of an upload
	Pass       string        // PASS; empty: no password
	Jobs       int           // checks running at once; more wait
	JobTimeout time.Duration // one check
	Info       func() Info   // nil: none
	Log        *slog.Logger

	auth   *auth
	store  *store
	slots  chan struct{}
	base   context.Context // ends with the server: running checks stop
	stop   context.CancelFunc
	wg     sync.WaitGroup
	static fs.FS
	once   sync.Once
}

// header is the request header every change needs.
const header = "X-AIR-Request"

// init prepares the server once.
func (a *Server) init() {
	a.once.Do(func() {
		a.auth = newAuth(a.Pass)
		a.store = newStore(time.Hour, 200)
		a.slots = make(chan struct{}, max(a.Jobs, 1))
		a.base, a.stop = context.WithCancel(context.Background())
		a.static, _ = fs.Sub(files, "static")

		if a.Log == nil {
			a.Log = slog.New(slog.DiscardHandler)
		}
		if a.JobTimeout <= 0 {
			a.JobTimeout = 15 * time.Minute
		}
	})
}

// Handler is the router.
func (a *Server) Handler() http.Handler {
	a.init()

	mux := http.NewServeMux()
	mux.Handle("GET /", http.FileServerFS(a.static))
	mux.HandleFunc("GET /api/session", a.session)
	mux.HandleFunc("POST /api/login", a.login)
	mux.HandleFunc("POST /api/logout", a.logout)
	mux.HandleFunc("GET /api/info", a.guard(a.info))
	mux.HandleFunc("POST /api/checks", a.guard(a.upload))
	mux.HandleFunc("GET /api/checks", a.guard(a.list))
	mux.HandleFunc("GET /api/checks/{id}", a.guard(a.get))
	mux.HandleFunc("DELETE /api/checks/{id}", a.guard(a.cancel))

	return a.headers(mux)
}

// Serve answers on lis until ctx ends, then stops the running checks and
// waits for their cleanup.
func (a *Server) Serve(ctx context.Context, lis net.Listener) error {
	srv := &http.Server{
		Handler:           a.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	errc := make(chan error, 1)
	go func() { errc <- srv.Serve(lis) }()

	var err error
	select {
	case <-ctx.Done():
	case err = <-errc:
	}

	sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	srv.Shutdown(sctx)

	a.stop()
	a.wg.Wait()

	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}

	return err
}

// headers are the security headers of every answer.
func (a *Server) headers(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		h.Set("Referrer-Policy", "no-referrer")

		if strings.HasPrefix(r.URL.Path, "/api/") {
			h.Set("Cache-Control", "no-store")
		}

		next.ServeHTTP(w, r)
	})
}

// guard requires the session and, for changes, the request header.
func (a *Server) guard(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		switch {
		case !a.auth.valid(r):
			a.fail(w, http.StatusUnauthorized, "unauthorized", "password required")
		case r.Method != http.MethodGet && r.Header.Get(header) != "1":
			a.fail(w, http.StatusForbidden, "forbidden", "missing "+header+" header")
		default:
			next(w, r)
		}
	}
}

// session tells the page whether it must ask for the password.
func (a *Server) session(w http.ResponseWriter, r *http.Request) {
	a.json(w, http.StatusOK, map[string]bool{"auth": a.auth.required(), "ok": a.auth.valid(r)})
}

// info is the instance: env, version, profiles, enabled providers.
func (a *Server) info(w http.ResponseWriter, r *http.Request) {
	info := Info{Profiles: []string{}, Providers: []string{}}
	if a.Info != nil {
		info = a.Info()
	}

	a.json(w, http.StatusOK, info)
}

// login checks the password.
func (a *Server) login(w http.ResponseWriter, r *http.Request) {
	if r.Header.Get(header) != "1" {
		a.fail(w, http.StatusForbidden, "forbidden", "missing "+header+" header")
		return
	}

	if !a.auth.required() {
		a.json(w, http.StatusOK, map[string]bool{"ok": true})
		return
	}

	var body struct {
		Password string `json:"password"`
	}

	err := json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&body)
	if err != nil {
		a.fail(w, http.StatusBadRequest, "bad_request", "password required")
		return
	}

	ok, throttled := a.auth.login(w, r, body.Password)
	switch {
	case throttled:
		a.fail(w, http.StatusTooManyRequests, "throttled", "too many wrong passwords: wait 10 minutes")
	case !ok:
		a.Log.Warn("web: wrong password", "client", a.auth.client(r))
		a.fail(w, http.StatusUnauthorized, "unauthorized", "wrong password")
	default:
		a.json(w, http.StatusOK, map[string]bool{"ok": true})
	}
}

// logout drops the session.
func (a *Server) logout(w http.ResponseWriter, r *http.Request) {
	a.auth.logout(w, r)
	a.json(w, http.StatusOK, map[string]bool{"ok": true})
}

// upload receives a track, streamed to disk and hashed, and starts its
// check; the same file with the same profile within the hour gets the
// earlier report (no provider is paid twice).
func (a *Server) upload(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, a.MaxSize+1<<20)

	mr, err := r.MultipartReader()
	if err != nil {
		a.fail(w, http.StatusBadRequest, "bad_request", "multipart form with a file expected")
		return
	}

	err = os.MkdirAll(a.TempDir, 0o700)
	if err != nil {
		a.fail(w, http.StatusInternalServerError, models.CodeInternal, "cannot store the upload")
		return
	}

	// the folder of the upload: job-web-*, so a crash leftover is cleaned
	// at the next start like any job folder
	dir, err := os.MkdirTemp(a.TempDir, "job-web-")
	if err != nil {
		a.fail(w, http.StatusInternalServerError, models.CodeInternal, "cannot store the upload")
		return
	}

	started := false
	defer func() {
		if !started {
			a.remove(dir)
		}
	}()

	up, code, err := a.receive(mr, filepath.Join(dir, "upload"))
	if err != nil {
		status := http.StatusBadRequest
		if code == models.CodeFileTooLarge {
			status = http.StatusRequestEntityTooLarge
		}

		a.fail(w, status, code, err.Error())
		return
	}

	c := &check{id: a.id(), name: up.name, profile: up.profile, size: up.info.Size, sha256: up.info.SHA256, created: time.Now(), stage: "queued"}

	// the same file again
	earlier := a.store.same(up.info.SHA256, up.profile)
	if earlier != nil {
		c.cached = true
		c.finish(earlier, false)
		a.store.add(c)
		a.Log.Info("web: same file checked before", "check", c.id)
		a.json(w, http.StatusOK, map[string]string{"id": c.id})
		return
	}

	a.store.add(c)
	started = true

	a.wg.Add(1)
	go a.run(c, dir, up.info)

	a.json(w, http.StatusOK, map[string]string{"id": c.id})
}

// upload is a received form.
type upload struct {
	name    string
	profile string
	info    downloader.Info
}

// profilePattern is a profile name.
var profilePattern = regexp.MustCompile(`^[a-z0-9_-]{1,32}$`)

// receive writes the file part to dst and reads the optional "profile"
// field (before the file); on error the job error code.
func (a *Server) receive(mr *multipart.Reader, dst string) (upload, string, error) {
	var up upload

	for {
		part, err := mr.NextPart()
		switch {
		case errors.Is(err, io.EOF):
			return up, "bad_request", errors.New("no file in the form")
		case err != nil:
			return up, "bad_request", errors.New("the form cannot be read")
		}

		if part.FormName() == "profile" {
			b, _ := io.ReadAll(io.LimitReader(part, 64))
			part.Close()

			p := strings.TrimSpace(string(b))
			if p != "" && !profilePattern.MatchString(p) {
				return up, models.CodeInvalidJob, errors.New("the profile is not a profile name")
			}
			up.profile = p
			continue
		}

		if part.FormName() != "file" {
			part.Close()
			continue
		}

		up.name = display(part.FileName())

		f, err := os.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err != nil {
			return up, models.CodeInternal, errors.New("cannot store the upload")
		}

		// at most MaxSize bytes, hashed on the way
		h := sha256.New()
		n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(part, a.MaxSize+1))
		cerr := f.Close()

		switch {
		case n > a.MaxSize:
			return up, models.CodeFileTooLarge, fmt.Errorf("the file is bigger than %d MB", a.MaxSize>>20)
		case err != nil:
			return up, "bad_request", errors.New("the upload was interrupted")
		case cerr != nil:
			return up, models.CodeInternal, errors.New("cannot store the upload")
		case n == 0:
			return up, models.CodeInvalidAudio, errors.New("the file is empty")
		}

		up.info = downloader.Info{Size: n, SHA256: hex.EncodeToString(h.Sum(nil))}
		return up, "", nil
	}
}

// run is the check of an upload: it waits for a slot, runs the pipeline
// and removes the upload folder.
func (a *Server) run(c *check, dir string, info downloader.Info) {
	defer a.wg.Done()
	defer a.remove(dir)

	ctx, cancel := context.WithTimeout(a.base, a.JobTimeout)
	defer cancel()

	c.mu.Lock()
	c.cancel = cancel
	c.mu.Unlock()

	// a slot: at most Jobs checks at once
	select {
	case a.slots <- struct{}{}:
	case <-ctx.Done():
		c.finish(a.cancelled(c), true)
		return
	}
	defer func() { <-a.slots }()

	j := &models.Job{
		JobID:   "web-" + c.id,
		Ext:     strings.TrimPrefix(strings.ToLower(filepath.Ext(c.name)), "."),
		Size:    info.Size,
		Title:   strings.TrimSuffix(c.name, filepath.Ext(c.name)),
		Created: c.created.Unix(),
		Options: models.DefaultOptions(),
	}
	j.Options.Profile = c.profile
	j.Options.Debug = true // the check page is the diagnostics tool

	res := a.Pipeline.ProcessFile(ctx, j, filepath.Join(dir, "upload"), info, c.progress)
	c.finish(res, c.stopped())

	a.Log.Info("web: check finished", "check", c.id, "status", string(res.Status), "profile", res.Profile, "elapsed_ms", res.ElapsedMS)
}

// cancelled is the report of a check stopped before it ran.
func (a *Server) cancelled(c *check) *models.Result {
	now := time.Now().Unix()

	return &models.Result{
		SchemaVersion: models.SchemaVersion,
		JobID:         "web-" + c.id,
		Status:        models.StatusCancelled,
		Recognition:   []*models.Recognition{},
		Profile:       c.profile,
		Created:       c.created.Unix(),
		Started:       now,
		Finished:      now,
		Providers:     map[string]*models.ProviderState{},
		Warnings:      []string{},
		Errors:        []*models.ProviderError{models.NewError(models.CodeCancelled, "the check was cancelled", false, nil)},
	}
}

// list is the recent checks without their reports.
func (a *Server) list(w http.ResponseWriter, r *http.Request) {
	out := []view{}
	for _, c := range a.store.list() {
		out = append(out, c.view(false))
	}

	a.json(w, http.StatusOK, out)
}

// get is one check with its report.
func (a *Server) get(w http.ResponseWriter, r *http.Request) {
	c := a.store.get(r.PathValue("id"))
	if c == nil {
		a.fail(w, http.StatusNotFound, "not_found", "no such check: they are kept for an hour")
		return
	}

	a.json(w, http.StatusOK, c.view(true))
}

// cancel stops a running check.
func (a *Server) cancel(w http.ResponseWriter, r *http.Request) {
	c := a.store.get(r.PathValue("id"))
	if c == nil {
		a.fail(w, http.StatusNotFound, "not_found", "no such check")
		return
	}

	c.stop()
	a.json(w, http.StatusOK, map[string]bool{"ok": true})
}

// remove deletes an upload folder, only inside TempDir.
func (a *Server) remove(dir string) {
	rel, err := filepath.Rel(a.TempDir, dir)
	if err != nil || rel == "." || strings.HasPrefix(rel, "..") || filepath.IsAbs(rel) {
		a.Log.Error("web: cleanup refused: folder outside TEMP_DIR")
		return
	}

	os.RemoveAll(dir)
}

// id is a random check id.
func (a *Server) id() string {
	b := make([]byte, 9)
	rand.Read(b)

	return hex.EncodeToString(b)
}

// json writes v.
func (a *Server) json(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

// fail writes an error.
func (a *Server) fail(w http.ResponseWriter, status int, code, message string) {
	a.json(w, status, map[string]string{"error": code, "message": message})
}

// display is a file name safe to show: the base name, printable, short.
func display(name string) string {
	name = filepath.Base(strings.ReplaceAll(name, "\\", "/"))

	var b strings.Builder
	for _, r := range name {
		if r >= 0x20 && r != 0x7f {
			b.WriteRune(r)
		}
	}

	out := strings.TrimSpace(b.String())
	if out == "" || out == "." || out == "/" {
		return "track"
	}

	for len(out) > 120 {
		_, size := utf8.DecodeLastRuneInString(out)
		out = out[:len(out)-size]
	}

	return out
}

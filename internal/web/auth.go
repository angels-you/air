package web

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

// auth is the optional password of the page (PASS). A login sets a signed
// cookie; the key is random per process, so a restart logs everybody out.
// Wrong passwords are throttled per client address.
type auth struct {
	pass []byte // sha256 of PASS; nil: no password
	key  []byte
	ttl  time.Duration

	mu     sync.Mutex
	failed map[string][]time.Time // failed logins of an address, last 10 minutes
}

// cookie is the session cookie name.
const cookie = "air_session"

// newAuth is the auth of pass; empty: open.
func newAuth(pass string) *auth {
	a := &auth{ttl: 7 * 24 * time.Hour, failed: map[string][]time.Time{}}

	a.key = make([]byte, 32)
	rand.Read(a.key)

	if pass != "" {
		sum := sha256.Sum256([]byte(pass))
		a.pass = sum[:]
	}

	return a
}

// required reports whether a password is set.
func (a *auth) required() bool {
	return a.pass != nil
}

// valid reports whether the request may use the page.
func (a *auth) valid(r *http.Request) bool {
	if !a.required() {
		return true
	}

	c, err := r.Cookie(cookie)
	if err != nil {
		return false
	}

	expiry, sig, ok := strings.Cut(c.Value, ".")
	if !ok {
		return false
	}

	unix, err := strconv.ParseInt(expiry, 10, 64)
	if err != nil || time.Now().Unix() > unix {
		return false
	}

	want := a.sign(expiry)
	return hmac.Equal([]byte(sig), []byte(want))
}

// sign is the signature of an expiry.
func (a *auth) sign(expiry string) string {
	m := hmac.New(sha256.New, a.key)
	m.Write([]byte("air-web|" + expiry))

	return hex.EncodeToString(m.Sum(nil))
}

// login checks the password and sets the cookie; false when it is wrong
// or the address tried too often.
func (a *auth) login(w http.ResponseWriter, r *http.Request, given string) (ok bool, throttled bool) {
	ip := a.client(r)

	if a.blocked(ip) {
		return false, true
	}

	sum := sha256.Sum256([]byte(given))
	if subtle.ConstantTimeCompare(sum[:], a.pass) != 1 {
		a.fail(ip)
		time.Sleep(500 * time.Millisecond) // slows a guessing loop
		return false, false
	}

	expiry := strconv.FormatInt(time.Now().Add(a.ttl).Unix(), 10)
	http.SetCookie(w, &http.Cookie{
		Name:     cookie,
		Value:    expiry + "." + a.sign(expiry),
		Path:     "/",
		MaxAge:   int(a.ttl.Seconds()),
		HttpOnly: true,
		Secure:   secure(r),
		SameSite: http.SameSiteStrictMode,
	})

	return true, false
}

// logout drops the cookie.
func (a *auth) logout(w http.ResponseWriter, r *http.Request) {
	http.SetCookie(w, &http.Cookie{Name: cookie, Value: "", Path: "/", MaxAge: -1, HttpOnly: true, Secure: secure(r), SameSite: http.SameSiteStrictMode})
}

// blocked: 5 wrong passwords within 10 minutes.
func (a *auth) blocked(ip string) bool {
	a.mu.Lock()
	defer a.mu.Unlock()

	a.prune(ip)
	return len(a.failed[ip]) >= 5
}

// fail records a wrong password.
func (a *auth) fail(ip string) {
	a.mu.Lock()
	defer a.mu.Unlock()

	a.prune(ip)
	a.failed[ip] = append(a.failed[ip], time.Now())
}

// prune drops the failures older than 10 minutes.
func (a *auth) prune(ip string) {
	var keep []time.Time
	for _, t := range a.failed[ip] {
		if time.Since(t) < 10*time.Minute {
			keep = append(keep, t)
		}
	}

	if len(keep) == 0 {
		delete(a.failed, ip)
		return
	}

	a.failed[ip] = keep
}

// client is the address of the peer; forwarded headers are not trusted.
func (a *auth) client(r *http.Request) string {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}

	return host
}

// secure: the cookie is https only behind https (a proxy says so).
func secure(r *http.Request) bool {
	return r.TLS != nil || r.Header.Get("X-Forwarded-Proto") == "https"
}

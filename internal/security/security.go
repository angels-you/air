// Package security holds the rules shared by every outbound connection
// and every log line: public addresses only for downloads, private
// addresses only for local workers, and redaction of secrets and
// presigned url queries.
package security

import (
	"errors"
	"fmt"
	"net"
	"net/url"
	"regexp"
	"strings"
	"syscall"
)

// PublicIP reports whether ip is a public unicast address: not loopback,
// private, link local, multicast, unspecified, carrier nat, 0/8,
// benchmarking (198.18/15), documentation or IPv4-mapped private ones.
func PublicIP(ip net.IP) bool {
	if v4 := ip.To4(); v4 != nil {
		ip = v4
	}

	switch {
	case ip.IsLoopback(),
		ip.IsPrivate(),
		ip.IsLinkLocalUnicast(),
		ip.IsLinkLocalMulticast(),
		ip.IsMulticast(),
		ip.IsUnspecified(),
		ip.IsInterfaceLocalMulticast():
		return false
	}

	v4 := ip.To4()
	if v4 == nil {

		// unique local fc00::/7 is IsPrivate; 64:ff9b::/96 maps IPv4
		if len(ip) == net.IPv6len && ip[0] == 0x00 && ip[1] == 0x64 && ip[2] == 0xff && ip[3] == 0x9b {
			return PublicIP(net.IP(ip[12:16]))
		}

		return true
	}

	switch {
	case v4[0] == 0:
		return false
	case v4[0] == 100 && v4[1]&0xc0 == 64: // 100.64/10 carrier nat
		return false
	case v4[0] == 192 && v4[1] == 0 && v4[2] == 0: // 192.0.0/24 protocol assignments
		return false
	case v4[0] == 192 && v4[1] == 0 && v4[2] == 2: // documentation
		return false
	case v4[0] == 198 && (v4[1] == 18 || v4[1] == 19): // benchmarking
		return false
	case v4[0] == 198 && v4[1] == 51 && v4[2] == 100: // documentation
		return false
	case v4[0] == 203 && v4[1] == 0 && v4[2] == 113: // documentation
		return false
	case v4[0] >= 240: // reserved and broadcast
		return false
	}

	return true
}

// PublicOnly is a net.Dialer Control that refuses private addresses: it
// runs after the dns lookup on the address really dialed, so dns
// rebinding cannot bypass it.
func PublicOnly(network, address string, _ syscall.RawConn) error {
	host, _, err := net.SplitHostPort(address)
	if err != nil {
		return err
	}

	ip := net.ParseIP(host)
	if ip == nil || !PublicIP(ip) {
		return ErrPrivateAddress
	}

	return nil
}

// PrivateOnly is a net.Dialer Control that refuses public addresses: the
// local workers must never be reached over the internet, so a wrong
// setting cannot send artist audio outside under the local label.
func PrivateOnly(network, address string, _ syscall.RawConn) error {
	host, _, err := net.SplitHostPort(address)
	if err != nil {
		return err
	}

	ip := net.ParseIP(host)
	switch {
	case ip == nil:
		return fmt.Errorf("security: %s is not an ip address", host)
	case PublicIP(ip):
		return ErrPublicAddress
	}

	return nil
}

// ErrPrivateAddress is a download to a private address.
var ErrPrivateAddress = errors.New("security: the address is private")

// ErrPublicAddress is a local worker on a public address.
var ErrPublicAddress = errors.New("security: a local worker must be on a private network")

// HostAllowed reports whether host is one of allowed or a subdomain of
// one; any host when allowed is empty.
func HostAllowed(host string, allowed []string) bool {
	if len(allowed) == 0 {
		return true
	}

	host = strings.ToLower(strings.TrimSuffix(host, "."))
	for _, h := range allowed {
		h = strings.ToLower(strings.TrimSpace(h))

		switch {
		case h == "":
			continue
		case host == h:
			return true
		case strings.HasSuffix(host, "."+h):
			return true
		}
	}

	return false
}

// RedactURL is the url without credentials, query and fragment.
func RedactURL(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		cut, _, _ := strings.Cut(raw, "?")
		return cut
	}

	u.User = nil
	u.RawQuery = ""
	u.ForceQuery = false
	u.Fragment = ""
	u.RawFragment = ""

	return u.String()
}

// RedactError cuts the url of an http client error to scheme, host and
// path: the query holds the presigned signature or an api key.
func RedactError(err error) error {
	var ue *url.Error
	if !errors.As(err, &ue) {
		return err
	}

	ue.URL = RedactURL(ue.URL)
	return err
}

// Redactor removes known secrets and url queries from text.
type Redactor struct {
	secrets []string
	query   *regexp.Regexp
	mask    string
}

// NewRedactor knows the secrets; values shorter than 6 characters are
// ignored (they would mask ordinary words).
func NewRedactor(secrets ...string) *Redactor {
	a := &Redactor{mask: "[REDACTED]"}
	a.query = regexp.MustCompile(`(?i)(\b[a-z][a-z0-9+.-]*://[^\s?#"'<>]+)\?[^\s"'<>]*`)

	for _, s := range secrets {
		s = strings.TrimSpace(s)
		if len(s) >= 6 {
			a.secrets = append(a.secrets, s)
		}
	}

	return a
}

// String is s without secrets and url queries.
func (a *Redactor) String(s string) string {
	for _, secret := range a.secrets {
		s = strings.ReplaceAll(s, secret, a.mask)
	}

	return a.query.ReplaceAllString(s, "$1?"+a.mask)
}

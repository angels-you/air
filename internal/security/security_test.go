package security

import (
	"errors"
	"net"
	"strings"
	"testing"
)

func TestPublicIP(t *testing.T) {
	cases := map[string]bool{
		"8.8.8.8":              true,
		"1.1.1.1":              true,
		"2606:4700:4700::1111": true,
		"127.0.0.1":            false,
		"10.1.2.3":             false,
		"172.16.0.1":           false,
		"192.168.1.1":          false,
		"169.254.169.254":      false, // cloud metadata
		"0.0.0.0":              false,
		"0.1.2.3":              false,
		"100.64.0.1":           false,
		"100.127.255.255":      false,
		"100.128.0.1":          true,
		"192.0.0.8":            false,
		"192.0.2.1":            false,
		"198.18.0.1":           false,
		"198.19.255.1":         false,
		"198.51.100.7":         false,
		"203.0.113.9":          false,
		"224.0.0.1":            false,
		"240.0.0.1":            false,
		"255.255.255.255":      false,
		"::1":                  false,
		"::":                   false,
		"fe80::1":              false,
		"fc00::1":              false,
		"fd12:3456::1":         false,
		"ff02::1":              false,
		"::ffff:127.0.0.1":     false,
		"::ffff:10.0.0.1":      false,
		"::ffff:8.8.8.8":       true,
		"64:ff9b::7f00:1":      false, // NAT64 of 127.0.0.1
		"64:ff9b::808:808":     true,  // NAT64 of 8.8.8.8
		"64:ff9b::a9fe:a9fe":   false, // NAT64 of 169.254.169.254
	}

	for s, want := range cases {
		ip := net.ParseIP(s)
		if ip == nil {
			t.Fatalf("bad test ip %s", s)
		}
		if got := PublicIP(ip); got != want {
			t.Errorf("PublicIP(%s) = %v, want %v", s, got, want)
		}
	}
}

func TestPublicOnlyPrivateOnly(t *testing.T) {
	if err := PublicOnly("tcp", "127.0.0.1:443", nil); !errors.Is(err, ErrPrivateAddress) {
		t.Errorf("PublicOnly loopback: %v", err)
	}
	if err := PublicOnly("tcp", "[::1]:443", nil); !errors.Is(err, ErrPrivateAddress) {
		t.Errorf("PublicOnly ::1: %v", err)
	}
	if err := PublicOnly("tcp", "8.8.8.8:443", nil); err != nil {
		t.Errorf("PublicOnly public: %v", err)
	}
	if err := PublicOnly("tcp", "nohostport", nil); err == nil {
		t.Error("PublicOnly accepted an address without port")
	}
	if err := PublicOnly("tcp", "example.com:443", nil); !errors.Is(err, ErrPrivateAddress) {
		t.Errorf("PublicOnly must refuse a non-ip host: %v", err)
	}

	if err := PrivateOnly("tcp", "10.0.0.5:8080", nil); err != nil {
		t.Errorf("PrivateOnly private: %v", err)
	}
	if err := PrivateOnly("tcp", "8.8.8.8:8080", nil); !errors.Is(err, ErrPublicAddress) {
		t.Errorf("PrivateOnly public: %v", err)
	}
	if err := PrivateOnly("tcp", "qwen:8080", nil); err == nil {
		t.Error("PrivateOnly accepted a host name")
	}
}

func TestHostAllowed(t *testing.T) {
	allowed := []string{"storage.example.com", " CDN.Example.org ", ""}

	cases := map[string]bool{
		"storage.example.com":          true,
		"STORAGE.example.com":          true,
		"storage.example.com.":         true,
		"eu.storage.example.com":       true,
		"a.b.cdn.example.org":          true,
		"cdn.example.org":              true,
		"example.com":                  false,
		"evilstorage.example.com":      false,
		"storage.example.com.evil.net": false,
		"example.org":                  false,
		"":                             false,
	}

	for host, want := range cases {
		if got := HostAllowed(host, allowed); got != want {
			t.Errorf("HostAllowed(%q) = %v, want %v", host, got, want)
		}
	}

	if !HostAllowed("anything.net", nil) {
		t.Error("an empty allowlist allows every host")
	}
}

func TestRedactURL(t *testing.T) {
	cases := map[string]string{
		"https://user:pass@s3.example.com/bucket/song.flac?X-Amz-Signature=abc&X-Amz-Credential=k#frag": "https://s3.example.com/bucket/song.flac",
		"https://s3.example.com/a.mp3?":    "https://s3.example.com/a.mp3",
		"https://s3.example.com/a.mp3":     "https://s3.example.com/a.mp3",
		"http://[::1]:9000/x?token=secret": "http://[::1]:9000/x",
	}

	for in, want := range cases {
		if got := RedactURL(in); got != want {
			t.Errorf("RedactURL(%q) = %q, want %q", in, got, want)
		}
	}

	// unparsable: still no query
	got := RedactURL("https://bad host/%zz?sig=secret")
	if strings.Contains(got, "secret") {
		t.Errorf("RedactURL kept the query of an invalid url: %q", got)
	}
}

func TestRedactor(t *testing.T) {
	r := NewRedactor("sk-verysecretkey", "  ", "short", "another-secret-value")

	in := `calling https://api.example.com/v1?key=sk-verysecretkey&x=1 with sk-verysecretkey and another-secret-value; short words stay; "https://s3.example.com/song.flac?X-Amz-Signature=deadbeef"`
	out := r.String(in)

	for _, bad := range []string{"sk-verysecretkey", "another-secret-value", "deadbeef", "x=1"} {
		if strings.Contains(out, bad) {
			t.Errorf("redacted text still holds %q: %s", bad, out)
		}
	}

	for _, keep := range []string{"short words stay", "https://api.example.com/v1?[REDACTED]", "https://s3.example.com/song.flac?[REDACTED]"} {
		if !strings.Contains(out, keep) {
			t.Errorf("redacted text lost %q: %s", keep, out)
		}
	}

	if got := NewRedactor().String("plain text without urls"); got != "plain text without urls" {
		t.Errorf("Redactor changed plain text: %q", got)
	}
}

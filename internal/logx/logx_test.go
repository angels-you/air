package logx

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

func TestRedaction(t *testing.T) {
	var buf bytes.Buffer
	log := New(&buf, "info", "json", "sk-secret-value")

	log.Info("download", "url", "https://storage.example.com/a.flac?X-Amz-Signature=abc", "err", errors.New("auth sk-secret-value failed"))
	log.Debug("hidden")

	out := buf.String()
	for _, bad := range []string{"sk-secret-value", "X-Amz-Signature", "hidden"} {
		if strings.Contains(out, bad) {
			t.Fatalf("leaked %q: %s", bad, out)
		}
	}
	if !strings.Contains(out, "storage.example.com/a.flac?[REDACTED]") {
		t.Fatalf("url: %s", out)
	}
}

func TestText(t *testing.T) {
	var buf bytes.Buffer
	New(&buf, "debug", "text").Debug("x", "k", "v")
	if !strings.Contains(buf.String(), "k=v") {
		t.Fatal(buf.String())
	}
}

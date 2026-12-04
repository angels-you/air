// Package logx makes the slog logger of AIR (JSON or text) with a
// redaction pass over every attribute: known secrets (api keys, nats
// credentials) and the query of any url (presigned signatures) never
// reach the output, whoever logs them.
package logx

import (
	"io"
	"log/slog"
	"strings"

	"github.com/angels-you/air/internal/security"
)

// New is a logger at level (debug, info, warn, error) in format (json,
// text) that redacts the secrets.
func New(w io.Writer, level, format string, secrets ...string) *slog.Logger {
	r := security.NewRedactor(secrets...)

	opts := &slog.HandlerOptions{
		Level:       Level(level),
		ReplaceAttr: Replace(r),
	}

	if format == "text" {
		return slog.New(slog.NewTextHandler(w, opts))
	}

	return slog.New(slog.NewJSONHandler(w, opts))
}

// Replace redacts one attribute: strings, errors and anything printed.
func Replace(r *security.Redactor) func(groups []string, attr slog.Attr) slog.Attr {
	return func(groups []string, attr slog.Attr) slog.Attr {
		v := attr.Value.Resolve()

		switch v.Kind() {
		case slog.KindString:
			attr.Value = slog.StringValue(r.String(v.String()))
		case slog.KindAny:
			switch x := v.Any().(type) {
			case error:
				attr.Value = slog.StringValue(r.String(x.Error()))
			case []byte:
				attr.Value = slog.StringValue(r.String(string(x)))
			case interface{ String() string }:
				attr.Value = slog.StringValue(r.String(x.String()))
			}
		}

		return attr
	}
}

// Level is the slog level of a name; info when unknown.
func Level(name string) slog.Level {
	switch strings.ToLower(name) {
	case "debug":
		return slog.LevelDebug
	case "warn", "warning":
		return slog.LevelWarn
	case "error":
		return slog.LevelError
	}

	return slog.LevelInfo
}

package models

import (
	"bytes"
	"encoding/json"
	"strconv"
)

// The track id of a job (Job.ID) belongs to the caller: AIR never reads
// it, only echoes it in every message of the job. It is an integer or a
// string; a job without one has a null id.

// ParseID reads an id as it is written in JSON, without the float64 of
// encoding/json: an integer is an int64 (a larger one a json.Number, still
// exact), a string a string, null or nothing nil. Any other value is
// returned as encoding/json decodes it and fails ValidID.
func ParseID(raw json.RawMessage) any {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return nil
	}

	if raw[0] == '"' {
		var s string
		if json.Unmarshal(raw, &s) == nil {
			return s
		}
	}

	n, err := strconv.ParseInt(string(raw), 10, 64)
	if err == nil {
		return n
	}

	var num json.Number
	if json.Unmarshal(raw, &num) == nil {
		if _, ferr := strconv.ParseUint(num.String(), 10, 64); ferr == nil {
			return num
		}
	}

	var v any
	json.Unmarshal(raw, &v)

	return v
}

// IDOf is the id of a JSON message (its "id" key).
func IDOf(data []byte) any {
	var head struct {
		ID json.RawMessage `json:"id"`
	}

	if json.Unmarshal(data, &head) != nil {
		return nil
	}

	return ParseID(head.ID)
}

// ValidID reports an id AIR accepts: none, an integer or a string of at
// most 256 bytes.
func ValidID(id any) bool {
	switch v := id.(type) {
	case nil, int64, int, int32, uint32, uint64, json.Number:
		return true
	case string:
		return len(v) <= 256
	}

	return false
}

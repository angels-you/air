// Package schema validates JSON documents against the JSON Schemas of
// schemas/: the job, the report, the provider result and the summary
// returned by OpenAI. It implements the subset those schemas use: type
// (one or a list, "null" included), properties, required,
// additionalProperties (bool or schema), items, enum, const, minimum,
// maximum, minLength, maxLength, minItems, maxItems, pattern, anyOf and
// local $ref to $defs or definitions.
package schema

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"regexp"
	"sort"
	"strings"
	"sync"
)

// Schema is a parsed schema document.
type Schema struct {
	root   map[string]any
	raw    []byte
	sha256 string

	mu       sync.Mutex
	patterns map[string]*regexp.Regexp
}

// Load reads a schema file.
func Load(path string) (*Schema, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}

	return Parse(data)
}

// Parse reads a schema document.
func Parse(data []byte) (*Schema, error) {
	var root map[string]any

	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	err := dec.Decode(&root)
	if err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}

	sum := sha256.Sum256(data)
	return &Schema{root: root, raw: data, sha256: hex.EncodeToString(sum[:]), patterns: map[string]*regexp.Regexp{}}, nil
}

// Edit is a copy of the schema changed by f: the summary schema with the
// genre reference as an enum. Its hash is the hash of the changed document.
func (a *Schema) Edit(f func(root map[string]any) error) (*Schema, error) {
	var root map[string]any

	dec := json.NewDecoder(bytes.NewReader(a.raw))
	dec.UseNumber()
	err := dec.Decode(&root)
	if err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}

	err = f(root)
	if err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}

	data, err := json.Marshal(root)
	if err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}

	return Parse(data)
}

// SHA256 of the schema file.
func (a *Schema) SHA256() string {
	return a.sha256
}

// Raw is the schema document as a generic value for a model request:
// without the root metadata (version, $id, $schema, $comment) that strict
// structured output modes may refuse.
func (a *Schema) Raw() map[string]any {
	var out map[string]any
	json.Unmarshal(a.raw, &out)

	for _, k := range []string{"version", "$id", "$schema", "$comment"} {
		delete(out, k)
	}

	return out
}

// Version is the "version" or "$id" of the schema.
func (a *Schema) Version() string {
	for _, k := range []string{"version", "$id"} {
		if s, ok := a.root[k].(string); ok {
			return s
		}
	}

	return ""
}

// Error is one violation at a JSON path.
type Error struct {
	Path    string
	Message string
}

// Errors are every violation of a document.
type Errors []Error

// Error lists the first violations.
func (a Errors) Error() string {
	var b strings.Builder
	for i, e := range a {
		if i == 10 {
			fmt.Fprintf(&b, "; and %d more", len(a)-10)
			break
		}
		if i > 0 {
			b.WriteString("; ")
		}
		b.WriteString(e.Path + ": " + e.Message)
	}

	return b.String()
}

// ValidateJSON validates a JSON document.
func (a *Schema) ValidateJSON(data []byte) error {
	var v any

	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	err := dec.Decode(&v)
	if err != nil {
		return Errors{{Path: "$", Message: "not valid json: " + err.Error()}}
	}

	return a.Validate(v)
}

// ValidateValue validates any Go value through its JSON encoding.
func (a *Schema) ValidateValue(v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return Errors{{Path: "$", Message: err.Error()}}
	}

	return a.ValidateJSON(data)
}

// Validate validates a decoded value (json.Number or float64 numbers).
func (a *Schema) Validate(v any) error {
	var errs Errors
	a.check(a.root, v, "$", &errs, 0)

	if len(errs) > 0 {
		return errs
	}

	return nil
}

// check validates v against s.
func (a *Schema) check(s map[string]any, v any, path string, errs *Errors, depth int) {
	if depth > 64 {
		*errs = append(*errs, Error{path, "schema too deep"})
		return
	}

	if ref, ok := s["$ref"].(string); ok {
		target := a.resolve(ref)
		if target == nil {
			*errs = append(*errs, Error{path, "unresolved $ref " + ref})
			return
		}

		a.check(target, v, path, errs, depth+1)
		return
	}

	if list, ok := s["anyOf"].([]any); ok {
		for _, alt := range list {
			m, _ := alt.(map[string]any)
			var sub Errors
			a.check(m, v, path, &sub, depth+1)
			if len(sub) == 0 {
				goto rest
			}
		}

		*errs = append(*errs, Error{path, "matches none of anyOf"})
		return
	}

rest:
	if t, ok := s["type"]; ok && !typeMatches(t, v) {
		*errs = append(*errs, Error{path, fmt.Sprintf("expected %v, got %s", t, kind(v))})
		return
	}

	if c, ok := s["const"]; ok && !equal(c, v) {
		*errs = append(*errs, Error{path, fmt.Sprintf("must be %v", c)})
	}

	if list, ok := s["enum"].([]any); ok {
		found := false
		for _, e := range list {
			if equal(e, v) {
				found = true
				break
			}
		}

		if !found {
			*errs = append(*errs, Error{path, fmt.Sprintf("must be one of %v", list)})
		}
	}

	switch x := v.(type) {
	case map[string]any:
		a.object(s, x, path, errs, depth)
	case []any:
		a.array(s, x, path, errs, depth)
	case string:
		a.str(s, x, path, errs)
	case json.Number:
		f, _ := x.Float64()
		a.num(s, f, path, errs)
	case float64:
		a.num(s, x, path, errs)
	}
}

// object checks properties, required and additionalProperties.
func (a *Schema) object(s map[string]any, v map[string]any, path string, errs *Errors, depth int) {
	props, _ := s["properties"].(map[string]any)

	if req, ok := s["required"].([]any); ok {
		for _, r := range req {
			name, _ := r.(string)
			if _, ok := v[name]; !ok {
				*errs = append(*errs, Error{path, "missing required property " + name})
			}
		}
	}

	keys := make([]string, 0, len(v))
	for k := range v {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	for _, k := range keys {
		item := v[k]
		sub := path + "." + k

		if ps, ok := props[k].(map[string]any); ok {
			a.check(ps, item, sub, errs, depth+1)
			continue
		}

		switch ap := s["additionalProperties"].(type) {
		case bool:
			if !ap {
				*errs = append(*errs, Error{sub, "additional property is not allowed"})
			}
		case map[string]any:
			a.check(ap, item, sub, errs, depth+1)
		}
	}
}

// array checks items and the size.
func (a *Schema) array(s map[string]any, v []any, path string, errs *Errors, depth int) {
	if n, ok := integer(s["minItems"]); ok && len(v) < n {
		*errs = append(*errs, Error{path, fmt.Sprintf("at least %d items", n)})
	}

	if n, ok := integer(s["maxItems"]); ok && len(v) > n {
		*errs = append(*errs, Error{path, fmt.Sprintf("at most %d items", n)})
	}

	items, ok := s["items"].(map[string]any)
	if !ok {
		return
	}

	for i, item := range v {
		a.check(items, item, fmt.Sprintf("%s[%d]", path, i), errs, depth+1)
	}
}

// str checks the length and the pattern.
func (a *Schema) str(s map[string]any, v string, path string, errs *Errors) {
	n := len([]rune(v))

	if m, ok := integer(s["minLength"]); ok && n < m {
		*errs = append(*errs, Error{path, fmt.Sprintf("at least %d characters", m)})
	}

	if m, ok := integer(s["maxLength"]); ok && n > m {
		*errs = append(*errs, Error{path, fmt.Sprintf("at most %d characters", m)})
	}

	if p, ok := s["pattern"].(string); ok {
		re := a.pattern(p)
		if re != nil && !re.MatchString(v) {
			*errs = append(*errs, Error{path, "does not match " + p})
		}
	}
}

// num checks the bounds and refuses NaN and Inf.
func (a *Schema) num(s map[string]any, v float64, path string, errs *Errors) {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		*errs = append(*errs, Error{path, "not a finite number"})
		return
	}

	if m, ok := float(s["minimum"]); ok && v < m {
		*errs = append(*errs, Error{path, fmt.Sprintf("must be >= %v", m)})
	}

	if m, ok := float(s["maximum"]); ok && v > m {
		*errs = append(*errs, Error{path, fmt.Sprintf("must be <= %v", m)})
	}
}

// pattern compiles and caches a regular expression.
func (a *Schema) pattern(p string) *regexp.Regexp {
	a.mu.Lock()
	defer a.mu.Unlock()

	if re, ok := a.patterns[p]; ok {
		return re
	}

	re, err := regexp.Compile(p)
	if err != nil {
		re = nil
	}

	a.patterns[p] = re
	return re
}

// resolve finds a local reference: #/$defs/x or #/definitions/x.
func (a *Schema) resolve(ref string) map[string]any {
	if !strings.HasPrefix(ref, "#/") {
		return nil
	}

	var cur any = a.root
	for _, part := range strings.Split(strings.TrimPrefix(ref, "#/"), "/") {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil
		}
		cur = m[part]
	}

	m, _ := cur.(map[string]any)
	return m
}

// typeMatches reports whether v has the type t (a name or a list).
func typeMatches(t any, v any) bool {
	switch x := t.(type) {
	case string:
		return isType(x, v)
	case []any:
		for _, item := range x {
			if name, ok := item.(string); ok && isType(name, v) {
				return true
			}
		}
	}

	return false
}

// isType reports whether v is of the JSON type name.
func isType(name string, v any) bool {
	switch name {
	case "null":
		return v == nil
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "string":
		_, ok := v.(string)
		return ok
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "number":
		switch v.(type) {
		case json.Number, float64:
			return true
		}
	case "integer":
		switch x := v.(type) {
		case json.Number:
			_, err := x.Int64()
			if err == nil {
				return true
			}
			f, err := x.Float64()
			return err == nil && f == math.Trunc(f)
		case float64:
			return x == math.Trunc(x)
		}
	}

	return false
}

// kind is the JSON type of v.
func kind(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case string:
		return "string"
	case map[string]any:
		return "object"
	case []any:
		return "array"
	case json.Number, float64:
		return "number"
	}

	return fmt.Sprintf("%T", v)
}

// equal compares two JSON values.
func equal(a, b any) bool {
	fa, oka := float(a)
	fb, okb := float(b)
	if oka && okb {
		return fa == fb
	}

	ja, _ := json.Marshal(a)
	jb, _ := json.Marshal(b)
	return bytes.Equal(ja, jb)
}

// float reads a number.
func float(v any) (float64, bool) {
	switch x := v.(type) {
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	case float64:
		return x, true
	case int:
		return float64(x), true
	}

	return 0, false
}

// integer reads an integer.
func integer(v any) (int, bool) {
	f, ok := float(v)
	return int(f), ok
}

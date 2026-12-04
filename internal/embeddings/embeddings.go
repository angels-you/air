// Package embeddings validates and normalizes vectors. Vectors of
// different spaces (type, provider, model, version) are never compared,
// averaged or mixed.
package embeddings

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/angels-you/air/models"
)

// ErrInvalid is a vector that cannot be published.
var ErrInvalid = errors.New("embeddings: invalid vector")

// Validate checks the length against Dimensions and refuses NaN, Inf and
// the zero vector.
func Validate(e *models.Embedding) error {
	switch {
	case e.Type == "":
		return fmt.Errorf("%w: no type", ErrInvalid)
	case e.Provider == "" || e.Model == "":
		return fmt.Errorf("%w: no provider or model", ErrInvalid)
	case len(e.Vector) == 0:
		return fmt.Errorf("%w: empty", ErrInvalid)
	case e.Dimensions != len(e.Vector):
		return fmt.Errorf("%w: %d values, %d dimensions declared", ErrInvalid, len(e.Vector), e.Dimensions)
	}

	zero := true
	for i, v := range e.Vector {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("%w: value %d is not finite", ErrInvalid, i)
		}

		if v != 0 {
			zero = false
		}
	}

	if zero {
		return fmt.Errorf("%w: zero vector", ErrInvalid)
	}

	return nil
}

// Norm is the L2 norm.
func Norm(v []float32) float64 {
	s := 0.0
	for _, x := range v {
		s += float64(x) * float64(x)
	}

	return math.Sqrt(s)
}

// Normalize scales v to unit length in place; false for a zero vector.
func Normalize(v []float32) bool {
	n := Norm(v)
	if n == 0 || math.IsNaN(n) || math.IsInf(n, 0) {
		return false
	}

	for i := range v {
		v[i] = float32(float64(v[i]) / n)
	}

	return true
}

// IsNormalized reports a unit vector within tolerance.
func IsNormalized(v []float32) bool {
	return math.Abs(Norm(v)-1) < 1e-3
}

// MeanPool is the element-wise mean of vectors of one space and length.
func MeanPool(list [][]float32) ([]float32, error) {
	if len(list) == 0 {
		return nil, fmt.Errorf("%w: nothing to pool", ErrInvalid)
	}

	n := len(list[0])
	sum := make([]float64, n)
	for _, v := range list {
		if len(v) != n {
			return nil, fmt.Errorf("%w: segments of different length", ErrInvalid)
		}

		for i, x := range v {
			sum[i] += float64(x)
		}
	}

	out := make([]float32, n)
	for i := range sum {
		out[i] = float32(sum[i] / float64(len(list)))
	}

	return out, nil
}

// Space is the identity of a vector space: only equal spaces compare.
func Space(e *models.Embedding) string {
	return strings.Join([]string{e.Provider, e.Model, e.Version, e.Type, fmt.Sprint(e.Dimensions)}, "/")
}

// Cosine is the cosine similarity of two vectors of the same space.
func Cosine(a, b *models.Embedding) (float64, error) {
	if Space(a) != Space(b) {
		return 0, fmt.Errorf("embeddings: %s and %s are different spaces", Space(a), Space(b))
	}

	dot := 0.0
	for i := range a.Vector {
		dot += float64(a.Vector[i]) * float64(b.Vector[i])
	}

	na, nb := Norm(a.Vector), Norm(b.Vector)
	if na == 0 || nb == 0 {
		return 0, fmt.Errorf("%w: zero vector", ErrInvalid)
	}

	return dot / (na * nb), nil
}

// Prepare validates e, sets its space and normalization flag, and
// normalizes it when normalize is set. A vector that fails validation is
// an error: it is dropped from the report with a warning, never cut.
func Prepare(e *models.Embedding, normalize bool) error {
	if e.Dimensions == 0 {
		e.Dimensions = len(e.Vector)
	}

	err := Validate(e)
	if err != nil {
		return err
	}

	if normalize && !IsNormalized(e.Vector) {
		Normalize(e.Vector)
	}

	unit := IsNormalized(e.Vector)
	e.Normalized = &unit
	e.Space = Space(e)

	return nil
}

// Size is the JSON size estimate of the vectors in bytes.
func Size(list []models.Embedding) int {
	n := 0
	for _, e := range list {
		n += len(e.Vector) * 12
	}

	return n
}

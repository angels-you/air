package embeddings

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/angels-you/air/models"
)

func emb(vec ...float32) *models.Embedding {
	return &models.Embedding{Type: models.EmbeddingAudio, Provider: "clap", Model: "m", Version: "1", Dimensions: len(vec), Vector: vec}
}

func TestValidate(t *testing.T) {
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	ninf := float32(math.Inf(-1))

	cases := []struct {
		name string
		e    *models.Embedding
		ok   bool
	}{
		{"valid", emb(0.1, 0.2, 0.3), true},
		{"nan", emb(0.1, nan, 0.3), false},
		{"inf", emb(inf, 0.2), false},
		{"-inf", emb(0.2, ninf), false},
		{"empty", emb(), false},
		{"zero vector", emb(0, 0, 0), false},
		{"wrong length", func() *models.Embedding { e := emb(1, 2, 3); e.Dimensions = 4; return e }(), false},
		{"no type", func() *models.Embedding { e := emb(1, 2); e.Type = ""; return e }(), false},
		{"no provider", func() *models.Embedding { e := emb(1, 2); e.Provider = ""; return e }(), false},
		{"no model", func() *models.Embedding { e := emb(1, 2); e.Model = ""; return e }(), false},
	}

	for _, c := range cases {
		err := Validate(c.e)
		if c.ok && err != nil {
			t.Errorf("%s: unexpected error %v", c.name, err)
		}
		if !c.ok && !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: want ErrInvalid, got %v", c.name, err)
		}
	}
}

func TestNormalize(t *testing.T) {
	v := []float32{3, 4}
	if !Normalize(v) {
		t.Fatal("Normalize refused a valid vector")
	}
	if math.Abs(float64(v[0])-0.6) > 1e-6 || math.Abs(float64(v[1])-0.8) > 1e-6 {
		t.Errorf("Normalize = %v", v)
	}
	if !IsNormalized(v) {
		t.Error("IsNormalized false after Normalize")
	}

	z := []float32{0, 0}
	if Normalize(z) {
		t.Error("Normalize accepted a zero vector")
	}
	if IsNormalized([]float32{1, 1}) {
		t.Error("IsNormalized true for norm sqrt(2)")
	}
	if Norm([]float32{3, 4}) != 5 {
		t.Error("Norm(3,4) != 5")
	}
}

func TestMeanPool(t *testing.T) {
	out, err := MeanPool([][]float32{{1, 2, 3}, {3, 4, 5}})
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{2, 3, 4}
	for i := range want {
		if out[i] != want[i] {
			t.Fatalf("MeanPool = %v, want %v", out, want)
		}
	}

	if _, err := MeanPool(nil); !errors.Is(err, ErrInvalid) {
		t.Errorf("MeanPool(nil): %v", err)
	}
	if _, err := MeanPool([][]float32{{1, 2}, {1}}); !errors.Is(err, ErrInvalid) {
		t.Errorf("MeanPool of different lengths: %v", err)
	}
}

func TestCosineSpaces(t *testing.T) {
	a, b := emb(1, 0), emb(1, 0)
	c, err := Cosine(a, b)
	if err != nil || math.Abs(c-1) > 1e-9 {
		t.Fatalf("Cosine same = %v, %v", c, err)
	}

	o := emb(0, 1)
	if c, _ := Cosine(a, o); math.Abs(c) > 1e-9 {
		t.Errorf("Cosine orthogonal = %v", c)
	}

	for name, mut := range map[string]func(e *models.Embedding){
		"provider": func(e *models.Embedding) { e.Provider = "mert" },
		"model":    func(e *models.Embedding) { e.Model = "other" },
		"version":  func(e *models.Embedding) { e.Version = "2" },
		"type":     func(e *models.Embedding) { e.Type = models.EmbeddingDescription },
		"dims":     func(e *models.Embedding) { e.Vector = []float32{1, 0, 0}; e.Dimensions = 3 },
	} {
		x := emb(1, 0)
		mut(x)
		if _, err := Cosine(a, x); err == nil || !strings.Contains(err.Error(), "different spaces") {
			t.Errorf("Cosine across %s: %v", name, err)
		}
	}

	if _, err := Cosine(emb(0, 0), emb(0, 0)); !errors.Is(err, ErrInvalid) {
		t.Errorf("Cosine of zero vectors: %v", err)
	}
}

func TestPrepare(t *testing.T) {
	e := emb(3, 4)
	e.Dimensions = 0
	if err := Prepare(e, true); err != nil {
		t.Fatal(err)
	}
	if e.Dimensions != 2 || e.Normalized == nil || !*e.Normalized || e.Space != Space(e) || e.Space == "" {
		t.Errorf("Prepare result: %+v", e)
	}

	raw := emb(3, 4)
	if err := Prepare(raw, false); err != nil {
		t.Fatal(err)
	}
	if raw.Vector[0] != 3 || raw.Normalized == nil || *raw.Normalized {
		t.Errorf("Prepare without normalize changed the vector or flag: %+v", raw)
	}

	bad := emb(1, float32(math.NaN()))
	if err := Prepare(bad, true); !errors.Is(err, ErrInvalid) {
		t.Errorf("Prepare NaN: %v", err)
	}

	if Size([]models.Embedding{*emb(1, 2, 3)}) != 36 {
		t.Error("Size estimate")
	}
}

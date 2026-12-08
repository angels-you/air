package nats

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/angels-you/air/internal/config"
	"github.com/angels-you/air/models"
)

// parts reads n part messages and checks that no more follow.
func (e *env) parts(t *testing.T, n int) []sentPart {
	t.Helper()

	var out []sentPart
	for len(out) < n {
		select {
		case p := <-e.part:
			out = append(out, p)
		case <-time.After(10 * time.Second):
			t.Fatalf("parts: %d of %d", len(out), n)
		}
	}

	select {
	case p := <-e.part:
		t.Fatalf("one part more: %s %s", p.subject, p.data)
	case <-time.After(300 * time.Millisecond):
	}

	return out
}

// whole is a report with data in every block.
func whole(d *Delivery) *models.Result {
	r := result(d, models.StatusComplete)
	r.Technical = &models.Technical{Format: "flac"}
	r.Music = &models.Music{}
	r.Embeddings = []models.Embedding{{Type: models.EmbeddingAudio, Vector: []float32{1}}, {Type: models.EmbeddingSearch, Vector: []float32{1}}}
	r.Parts = map[string]*models.PartState{}
	for _, key := range models.PartKeys {
		r.Parts[key] = &models.PartState{Status: models.StatusComplete}
	}

	return r
}

func TestPartsEarlyThenTheRest(t *testing.T) {
	sent := make(chan struct{})
	p := &scripted{fn: func(d *Delivery, n int) *models.Result {
		r := whole(d)

		// the job runs on: base is already in the stream
		d.Part(r.Message("base"))
		<-sent

		return r
	}}
	e := start(t, p, nil)

	e.send(t, `{"job_id":"p1","id":"track-1","url":"https://x/a.flac"}`)

	first := e.parts(t, 1)[0]
	if first.subject != e.cfg.ResultBase || first.head.Part != models.PartBase || first.head.ID != "track-1" || first.head.Status != models.StatusComplete {
		t.Fatalf("early part = %s %+v", first.subject, first.head)
	}
	close(sent)

	// the rest once each, the end last; base not again
	rest := e.parts(t, 10)
	seen := map[string]int{}
	for _, m := range rest {
		seen[m.subject]++
		if m.head.JobID != "p1" || m.head.ID != "track-1" || e.cfg.Subject(m.head.Part) != m.subject {
			t.Fatalf("part = %s %+v", m.subject, m.head)
		}
	}
	for _, subject := range e.cfg.Results() {
		want := 1
		if subject == e.cfg.ResultBase {
			want = 0
		}
		if seen[subject] != want {
			t.Fatalf("%s came %d times, want %d: %v", subject, seen[subject], want, seen)
		}
	}
	if last := rest[len(rest)-1]; last.head.Part != models.PartComplete || last.head.Status != models.StatusComplete {
		t.Fatalf("the last part = %+v", last.head)
	}

	// the vectors of the audio only
	for _, m := range rest {
		if m.head.Part == models.PartVectors {
			var v models.ResultVectors
			json.Unmarshal(m.data, &v)
			if len(v.Embeddings) != 1 || v.Embeddings[0].Type != models.EmbeddingAudio {
				t.Fatalf("vectors = %+v", v.Embeddings)
			}
		}
	}

	// the end of the job is the only final message
	if r := e.next(t); r.JobID != "p1" || r.ID != "track-1" || len(r.Parts) != len(models.PartKeys) || r.Status != models.StatusComplete {
		t.Fatalf("%+v", r)
	}

	// a second delivery publishes the stored report: the stream holds every part already
	e.send(t, `{"job_id":"p1","id":"track-1","url":"https://x/a.flac"}`)
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		var b strings.Builder
		e.m.WritePrometheus(&b)
		if strings.Contains(b.String(), "reporter_jobs_republished_total 1") {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if p.count("p1") != 1 {
		t.Fatalf("processed %d times", p.count("p1"))
	}
	e.parts(t, 0)
}

func TestPartsOfAFailedAndAnInvalidJob(t *testing.T) {
	p := &scripted{fn: func(d *Delivery, n int) *models.Result {
		r := result(d, models.StatusFailed)
		r.Errors = []*models.ProviderError{models.NewError(models.CodeInvalidAudio, "not audio", false, nil)}
		return r
	}}
	e := start(t, p, nil)

	// failed before its parts were known: every part says so
	e.send(t, `{"job_id":"f1","id":42,"url":"https://x/a.flac"}`)
	for _, m := range e.parts(t, 11) {
		if m.head.ID != int64(42) || m.head.Status != models.StatusFailed || len(m.head.Errors) != 1 || m.head.Errors[0].Code != models.CodeInvalidAudio {
			t.Fatalf("part = %s %+v", m.subject, m.head)
		}
	}
	e.next(t)

	// a job that does not fit the model is answered the same way
	e.send(t, `{"job_id":"f2","id":"track-2","uid":"not a number"}`)
	for _, m := range e.parts(t, 11) {
		if m.head.JobID != "f2" || m.head.ID != "track-2" || m.head.Status != models.StatusFailed || m.head.Errors[0].Code != models.CodeInvalidJob {
			t.Fatalf("part = %s %+v", m.subject, m.head)
		}
	}
	if p.count("f2") != 0 {
		t.Fatal("an invalid job must not be processed")
	}
}

func TestLargePartInObjectStore(t *testing.T) {
	big := strings.Repeat("x", 4000)
	p := &scripted{fn: func(d *Delivery, n int) *models.Result {
		r := whole(d)
		r.Metadata = map[string]any{"big": big}
		return r
	}}
	e := start(t, p, func(c *config.NATS) { c.MaxPayload = 1500 })

	e.send(t, `{"job_id":"big1","id":1}`)

	var stub *sentPart
	for _, m := range e.parts(t, 11) {
		if m.head.Part == models.PartFingerprint {
			stub = &m
		} else if m.head.Object != nil {
			t.Fatalf("%s went through the object store", m.subject)
		}
	}

	// the head with the reference; the part itself is the object
	if stub == nil || stub.head.Object == nil || len(stub.data) > 1500 || stub.head.ID != int64(1) || stub.head.Status != models.StatusComplete || strings.Contains(string(stub.data), big) {
		t.Fatalf("fingerprint = %+v", stub)
	}

	obj, _ := e.js.ObjectStore(context.Background(), e.cfg.ObjectBucket)
	data, err := obj.GetBytes(context.Background(), stub.head.Object.Name)
	if err != nil || !strings.Contains(string(data), big) || int64(len(data)) != stub.head.Object.Size {
		t.Fatalf("object: %v", err)
	}

	var full models.ResultFingerprint
	if err := json.Unmarshal(data, &full); err != nil || full.JobID != "big1" || full.Metadata["big"] != big {
		t.Fatalf("stored part = %+v, %v", full.PartHead, err)
	}
}

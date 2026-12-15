package airnats

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/nats-io/nats.go/jetstream"

	"github.com/angels-you/air/models"
)

// subject of a part: Config.Subjects, else ai.air.result.<part>.
func (a *Config) subject(part models.Part) string {
	if s := a.Subjects[part]; s != "" {
		return s
	}

	return "ai.air.result." + string(part)
}

// SubscribeBase calls fn with the technical analysis of every job: format,
// loudness, quality. It is the first part of a job. stop ends the
// subscription.
func (a *Client) SubscribeBase(fn func(v models.ResultBase)) (stop func(), err error) {
	return subscribe(a, models.PartBase, fn)
}

// SubscribeFingerprint calls fn with what identifies the recording of
// every job, including all audio and lyrics candidates in Recognition.
func (a *Client) SubscribeFingerprint(fn func(v models.ResultFingerprint)) (stop func(), err error) {
	return subscribe(a, models.PartFingerprint, fn)
}

// SubscribeTone calls fn with the measured music of every job: bpm, key,
// features, spectrum. It never waits for a structure model.
func (a *Client) SubscribeTone(fn func(v models.ResultTone)) (stop func(), err error) {
	return subscribe(a, models.PartTone, fn)
}

// SubscribeStruct calls fn with the structure of the track of every job
// and, when the structure analyzer measures one, its beat grid.
func (a *Client) SubscribeStruct(fn func(v models.ResultStruct)) (stop func(), err error) {
	return subscribe(a, models.PartStruct, fn)
}

// SubscribeLyrics calls fn with the vocals of every job: the language, the
// words when transcribed, the stems of the separation.
func (a *Client) SubscribeLyrics(fn func(v models.ResultLyrics)) (stop func(), err error) {
	return subscribe(a, models.PartLyrics, fn)
}

// SubscribeGenres calls fn with the genres of every job.
func (a *Client) SubscribeGenres(fn func(v models.ResultGenres)) (stop func(), err error) {
	return subscribe(a, models.PartGenres, fn)
}

// SubscribeMood calls fn with the moods, emotions and activities of every
// job.
func (a *Client) SubscribeMood(fn func(v models.ResultMood)) (stop func(), err error) {
	return subscribe(a, models.PartMood, fn)
}

// SubscribeSum calls fn with the descriptions of the summary of every job.
func (a *Client) SubscribeSum(fn func(v models.ResultSum)) (stop func(), err error) {
	return subscribe(a, models.PartSum, fn)
}

// SubscribeSimilar calls fn with the similar artists and tracks of every
// job.
func (a *Client) SubscribeSimilar(fn func(v models.ResultSimilar)) (stop func(), err error) {
	return subscribe(a, models.PartSimilar, fn)
}

// SubscribeVectors calls fn with the audio embeddings of every job.
func (a *Client) SubscribeVectors(fn func(v models.ResultVectors)) (stop func(), err error) {
	return subscribe(a, models.PartVectors, fn)
}

// SubscribeComplete calls fn when a job has ended, after its other parts:
// the status of the job, the state of every part and provider, the cost.
// It is the only final message of a job.
func (a *Client) SubscribeComplete(fn func(v models.ResultComplete)) (stop func(), err error) {
	return subscribe(a, models.PartComplete, fn)
}

// errNotPart: the message is not a part message.
var errNotPart = errors.New("air client: not a part message")

// subscribe reads the subject of part and calls fn with every message.
// With Config.Durable it is a durable consumer named <durable>_<part>: a
// message is acked when fn returns and redelivered when the body of a
// reference cannot be read. Without it, it is an ordered consumer from
// now on, made again by the library after a break.
func subscribe[T any](a *Client, part models.Part, fn func(T)) (func(), error) {
	if a.nc == nil || a.nc.IsClosed() {
		return nil, ErrClosed
	}
	if fn == nil {
		return nil, errors.New("air client: a subscription needs a handler")
	}

	ctx, cancel := context.WithTimeout(context.Background(), a.cfg.PublishTimeout)
	defer cancel()

	subject := a.cfg.subject(part)

	var cons jetstream.Consumer
	var err error

	if a.cfg.Durable != "" {
		cons, err = a.js.CreateOrUpdateConsumer(ctx, a.cfg.StreamOut, jetstream.ConsumerConfig{
			Durable:       strings.NewReplacer(".", "_", " ", "_", "*", "_", ">", "_").Replace(a.cfg.Durable) + "_" + string(part),
			Description:   "AIR " + string(part) + " reader",
			FilterSubject: subject,
			AckPolicy:     jetstream.AckExplicitPolicy,
			AckWait:       time.Minute,
			MaxDeliver:    -1,
		})
	} else {
		cons, err = a.js.OrderedConsumer(ctx, a.cfg.StreamOut, jetstream.OrderedConsumerConfig{
			FilterSubjects: []string{subject},
			DeliverPolicy:  jetstream.DeliverNewPolicy,
		})
	}
	if err != nil {
		return nil, fmt.Errorf("air client: %s on %s (is the service running with its stream?): %w", subject, a.cfg.StreamOut, err)
	}

	run, err := cons.Consume(func(msg jetstream.Msg) {
		var v T

		err := a.part(msg.Data(), &v)
		switch {
		case errors.Is(err, errNotPart):
			msg.Term()
			return
		case err != nil:
			msg.NakWithDelay(10 * time.Second)
			return
		}

		fn(v)
		msg.Ack()
	})
	if err != nil {
		return nil, fmt.Errorf("air client: %s: %w", subject, err)
	}

	return run.Stop, nil
}

// part decodes a part message into v (a pointer to a models.Result* part).
// The body of a reference (PartHead.Object) is read from the object
// store; the reference stays in the head.
func (a *Client) part(data []byte, v any) error {
	if json.Unmarshal(data, v) != nil {
		return errNotPart
	}

	head, ok := v.(interface{ Head() *models.PartHead })
	if !ok || head.Head().JobID == "" {
		return errNotPart
	}

	h := head.Head()

	if ref := h.Object; ref != nil {
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()

		store, err := a.js.ObjectStore(ctx, ref.Bucket)
		if err != nil {
			return fmt.Errorf("air client: object store %s: %w", ref.Bucket, err)
		}

		full, err := store.GetBytes(ctx, ref.Name)
		if err != nil {
			return fmt.Errorf("air client: large part %s (expired?): %w", ref.Name, err)
		}

		jobID := h.JobID
		err = json.Unmarshal(full, v)
		if err != nil || h.JobID != jobID {
			return fmt.Errorf("air client: large part %s is not the part of the job", ref.Name)
		}

		h.Object = ref
	}

	// exact: never the float64 of encoding/json
	h.ID = models.IDOf(data)

	return nil
}

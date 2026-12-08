package nats

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"sync"
	"time"

	"github.com/nats-io/nats.go/jetstream"

	"github.com/angels-you/air/models"
)

// parts publishes the part messages of one delivery, each on the subject
// of its part (NATS_RESULT_<PART>) with job_id and the key of the part as
// the message id, and remembers the confirmed ones: what the job did not
// get through while it ran goes out with the final report.
type parts struct {
	c     *Consumer
	jobID string
	log   *slog.Logger

	mu   sync.Mutex
	sent map[string]bool
}

// packet is one marshalled part.
type packet struct {
	msg  *models.Message
	data []byte
}

// newParts for a delivery of jobID.
func (a *Consumer) newParts(jobID string, log *slog.Logger) *parts {
	return &parts{c: a, jobID: jobID, log: log, sent: map[string]bool{}}
}

// earlyTimeout bounds the publish of a part of a running job: the job does
// not wait for NATS, the part goes with the final report instead.
const earlyTimeout = 10 * time.Second

// early publishes a part of a running job (Delivery.Part); a failure is
// logged and left to the final report.
func (a *parts) early(m *models.Message) {
	p, err := a.pack(m)
	if err == nil {
		err = a.publish(p, min(earlyTimeout, a.c.cfg.AckWait))
	}

	if err != nil {
		a.log.Warn("nats: part not published, it goes with the report", "part", m.Key, "error", err.Error())
	}
}

// pack marshals a part.
func (a *parts) pack(m *models.Message) (*packet, error) {
	data, err := json.Marshal(m.Body)
	if err != nil {
		return nil, fmt.Errorf("part %s json: %w", m.Key, err)
	}

	return &packet{msg: m, data: data}, nil
}

// pending are the data parts of the report not confirmed yet, marshalled.
func (a *parts) pending(res *models.Result) []*packet {
	var out []*packet

	for _, m := range res.Messages() {
		a.mu.Lock()
		sent := a.sent[m.Key]
		a.mu.Unlock()

		if sent {
			continue
		}

		p, err := a.pack(m)
		if err != nil {
			a.log.Error("nats: part dropped", "part", m.Key, "error", err.Error())
			continue
		}

		out = append(out, p)
	}

	return out
}

// publish sends one part and waits for the confirmation of JetStream. A
// part larger than a message, or marked large, is stored in the object
// store and its head published with the reference; when it cannot be
// stored, the head says the part failed for its size.
func (a *parts) publish(p *packet, timeout time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	m, data := p.msg, p.data

	subject := a.c.cfg.Subject(m.Part)
	if subject == "" {
		return fmt.Errorf("part %s has no subject", m.Part)
	}

	if max := a.c.maxPayload(); len(data) > max || m.Large {
		ref, err := a.c.store.SavePart(ctx, a.jobID, m.Key, data)
		head := m.Stub(ref)

		if err != nil {
			// too large and not stored: an explicit failure of the part,
			// never a cut one
			a.log.Error("nats: large part not stored", "part", m.Key, "bytes", len(data), "error", err.Error())
			head.Status = models.StatusFailed
			head.Errors = append(head.Errors[:len(head.Errors):len(head.Errors)], models.NewError(models.CodePayloadTooLarge,
				fmt.Sprintf("the part has %d bytes, the NATS limit is %d and the object store failed", len(data), max), false, nil))
		} else {
			a.log.Info("nats: large part in the object store", "part", m.Key, "bytes", len(data), "object", ref.Name)
		}

		data, _ = json.Marshal(head)
	}

	_, err := a.c.js.Publish(ctx, subject, data, jetstream.WithMsgID(a.jobID+"."+m.Key))
	if err != nil {
		return fmt.Errorf("publish %s: %w", subject, err)
	}

	a.mu.Lock()
	a.sent[m.Key] = true
	a.mu.Unlock()

	return nil
}

// finish publishes the rest of the data parts and then the end of the
// job. An unconfirmed publish naks the job message: the next delivery
// finds the stored report and publishes again. It reports success.
func (a *parts) finish(msg jetstream.Msg, res *models.Result, rest []*packet, delivered uint64) bool {
	for _, p := range rest {
		err := a.publish(p, a.c.cfg.AckWait)
		if err != nil {
			return a.failed(msg, delivered, p.msg.Key, err)
		}
	}

	end, err := a.pack(res.Complete())
	if err == nil {
		err = a.publish(end, a.c.cfg.AckWait)
	}
	if err != nil {
		return a.failed(msg, delivered, string(models.PartComplete), err)
	}

	return true
}

// failed naks the job message after an unpublished part.
func (a *parts) failed(msg jetstream.Msg, delivered uint64, key string, err error) bool {
	a.log.Warn("nats: part not published, retry later", "part", key, "error", err.Error())
	a.c.settle(msg.NakWithDelay(a.c.backoff(delivered)), "nak", a.jobID)

	return false
}

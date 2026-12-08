// Package storage keeps the job state of AIR in NATS JetStream, shared by
// every instance; no other database.
//
//	KV  lock.<job>             the instance running the job and its lease
//	KV  async.<job>.<provider> the external id of an async analysis
//	OBJ provider/<job>/<name>  a paid provider result, reused on redelivery
//	OBJ result/<job>.json      the final report: republished without a new
//	                           paid analysis; also the large payload fallback
//
// <job> is a hash of the job_id: any job_id is a valid key. The buckets
// expire by age (NATS_KV_TTL, NATS_OBJECT_TTL). Nothing here holds audio:
// the source files live only in the temp folder of the job.
package storage

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/nats-io/nats.go/jetstream"

	"github.com/angels-you/air/models"
)

// ErrLocked: another live instance runs the job.
var ErrLocked = errors.New("storage: the job runs on another instance")

// ErrNotFound: nothing stored.
var ErrNotFound = errors.New("storage: not found")

// Config of the buckets.
type Config struct {
	KVBucket     string
	KVTTL        time.Duration
	ObjectBucket string
	ObjectTTL    time.Duration
	Storage      string // file or memory
	Replicas     int
	Setup        bool // make or update the buckets
}

// Store is the NATS state of the jobs.
type Store struct {
	kv     jetstream.KeyValue
	obj    jetstream.ObjectStore
	bucket string
}

// Open makes (Setup) or binds the buckets.
func Open(ctx context.Context, js jetstream.JetStream, cfg Config) (*Store, error) {
	storage := jetstream.FileStorage
	if cfg.Storage == "memory" {
		storage = jetstream.MemoryStorage
	}

	var (
		kv  jetstream.KeyValue
		obj jetstream.ObjectStore
		err error
	)

	if cfg.Setup {
		kv, err = js.CreateOrUpdateKeyValue(ctx, jetstream.KeyValueConfig{
			Bucket: cfg.KVBucket, Description: "AIR job locks and async provider ids",
			TTL: cfg.KVTTL, Storage: storage, Replicas: cfg.Replicas, History: 1,
		})
	} else {
		kv, err = js.KeyValue(ctx, cfg.KVBucket)
	}
	if err != nil {
		return nil, fmt.Errorf("storage: kv %s: %w", cfg.KVBucket, err)
	}

	if cfg.Setup {
		obj, err = js.CreateOrUpdateObjectStore(ctx, jetstream.ObjectStoreConfig{
			Bucket: cfg.ObjectBucket, Description: "AIR provider results and reports",
			TTL: cfg.ObjectTTL, Storage: storage, Replicas: cfg.Replicas,
		})
	} else {
		obj, err = js.ObjectStore(ctx, cfg.ObjectBucket)
	}
	if err != nil {
		return nil, fmt.Errorf("storage: object store %s: %w", cfg.ObjectBucket, err)
	}

	return &Store{kv: kv, obj: obj, bucket: cfg.ObjectBucket}, nil
}

// Key is the hash of a job id used in every key.
func Key(jobID string) string {
	h := sha256.Sum256([]byte(jobID))
	return hex.EncodeToString(h[:16])
}

// lease is the value of a lock.
type lease struct {
	Worker string `json:"worker"`
	Until  int64  `json:"until"` // unix ms
}

// Lock is a held job lock.
type Lock struct {
	store    *Store
	key      string
	worker   string
	revision uint64
}

// Lock takes the lock of a job for ttl. A lock whose lease ended (a
// crashed instance) is taken over; a live one is ErrLocked.
func (a *Store) Lock(ctx context.Context, jobID, worker string, ttl time.Duration) (*Lock, error) {
	key := "lock." + Key(jobID)
	value, _ := json.Marshal(lease{Worker: worker, Until: time.Now().Add(ttl).UnixMilli()})

	rev, err := a.kv.Create(ctx, key, value)
	if err == nil {
		return &Lock{store: a, key: key, worker: worker, revision: rev}, nil
	}

	if !errors.Is(err, jetstream.ErrKeyExists) {
		return nil, fmt.Errorf("storage: lock: %w", err)
	}

	entry, err := a.kv.Get(ctx, key)
	if errors.Is(err, jetstream.ErrKeyNotFound) {
		// released between both calls: try once more
		rev, err = a.kv.Create(ctx, key, value)
		if err != nil {
			return nil, ErrLocked
		}
		return &Lock{store: a, key: key, worker: worker, revision: rev}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("storage: lock: %w", err)
	}

	var held lease
	json.Unmarshal(entry.Value(), &held)
	if held.Until > time.Now().UnixMilli() && held.Worker != worker {
		return nil, ErrLocked
	}

	// stale or ours from an earlier delivery: take it over atomically
	rev, err = a.kv.Update(ctx, key, value, entry.Revision())
	if err != nil {
		return nil, ErrLocked
	}

	return &Lock{store: a, key: key, worker: worker, revision: rev}, nil
}

// Refresh extends the lease; an error means the lock is lost.
func (a *Lock) Refresh(ctx context.Context, ttl time.Duration) error {
	value, _ := json.Marshal(lease{Worker: a.worker, Until: time.Now().Add(ttl).UnixMilli()})

	rev, err := a.store.kv.Update(ctx, a.key, value, a.revision)
	if err != nil {
		return fmt.Errorf("storage: lock lost: %w", err)
	}

	a.revision = rev
	return nil
}

// Release frees the lock if still ours.
func (a *Lock) Release(ctx context.Context) error {
	err := a.store.kv.Delete(ctx, a.key, jetstream.LastRevision(a.revision))
	if err != nil && !errors.Is(err, jetstream.ErrKeyNotFound) {
		return fmt.Errorf("storage: unlock: %w", err)
	}

	return nil
}

// stored is a paid provider result with its typed outputs and the hash
// of the source it describes.
type stored struct {
	SHA256 string                 `json:"sha256"`
	Saved  int64                  `json:"saved"`
	Result *models.ProviderResult `json:"result"`
	Out    *models.Outputs        `json:"out,omitempty"`
}

// providerName of a stored result.
func providerName(jobID, provider string) string {
	return "provider/" + Key(jobID) + "/" + provider
}

// SaveResult keeps a paid result (providers.Store).
func (a *Store) SaveResult(ctx context.Context, jobID, provider, sha string, r *models.ProviderResult) error {
	data, err := json.Marshal(stored{SHA256: sha, Saved: time.Now().Unix(), Result: r, Out: r.Out})
	if err != nil {
		return err
	}

	_, err = a.obj.PutBytes(ctx, providerName(jobID, provider), data)
	return err
}

// LoadResult is a paid result of the same source, or ErrNotFound
// (providers.Store).
func (a *Store) LoadResult(ctx context.Context, jobID, provider, sha string) (*models.ProviderResult, error) {
	data, err := a.obj.GetBytes(ctx, providerName(jobID, provider))
	if errors.Is(err, jetstream.ErrObjectNotFound) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}

	var s stored
	err = json.Unmarshal(data, &s)
	if err != nil || s.Result == nil {
		return nil, ErrNotFound
	}

	// another file under the same job id: never reuse
	if s.SHA256 != sha {
		return nil, ErrNotFound
	}

	s.Result.Out = s.Out
	return s.Result, nil
}

// asyncKey of an external id.
func asyncKey(jobID, provider string) string {
	return "async." + Key(jobID) + "." + provider
}

// SaveAsync keeps the external id of a submitted analysis (providers.Store).
func (a *Store) SaveAsync(ctx context.Context, jobID, provider, externalID string) error {
	_, err := a.kv.Put(ctx, asyncKey(jobID, provider), []byte(externalID))
	return err
}

// LoadAsync is the external id or ErrNotFound (providers.Store).
func (a *Store) LoadAsync(ctx context.Context, jobID, provider string) (string, error) {
	e, err := a.kv.Get(ctx, asyncKey(jobID, provider))
	if errors.Is(err, jetstream.ErrKeyNotFound) {
		return "", ErrNotFound
	}
	if err != nil {
		return "", err
	}

	return string(e.Value()), nil
}

// ClearAsync forgets the external id (providers.Store).
func (a *Store) ClearAsync(ctx context.Context, jobID, provider string) error {
	err := a.kv.Delete(ctx, asyncKey(jobID, provider))
	if errors.Is(err, jetstream.ErrKeyNotFound) {
		return nil
	}

	return err
}

// resultName of a final report.
func resultName(jobID string) string {
	return "result/" + Key(jobID) + ".json"
}

// SaveReport keeps the final report JSON; the reference names it.
func (a *Store) SaveReport(ctx context.Context, jobID string, data []byte) (*models.ObjectRef, error) {
	name := resultName(jobID)

	_, err := a.obj.PutBytes(ctx, name, data)
	if err != nil {
		return nil, fmt.Errorf("storage: report: %w", err)
	}

	h := sha256.Sum256(data)
	return &models.ObjectRef{Bucket: a.bucket, Name: name, Size: int64(len(data)), SHA256: hex.EncodeToString(h[:])}, nil
}

// SavePart keeps one part of a report too large for a message, under the
// key of the part; the reference names it.
func (a *Store) SavePart(ctx context.Context, jobID, key string, data []byte) (*models.ObjectRef, error) {
	name := "result/" + Key(jobID) + "." + key + ".json"

	_, err := a.obj.PutBytes(ctx, name, data)
	if err != nil {
		return nil, fmt.Errorf("storage: part %s: %w", key, err)
	}

	h := sha256.Sum256(data)
	return &models.ObjectRef{Bucket: a.bucket, Name: name, Size: int64(len(data)), SHA256: hex.EncodeToString(h[:])}, nil
}

// LoadReport is the stored final report JSON or ErrNotFound.
func (a *Store) LoadReport(ctx context.Context, jobID string) ([]byte, error) {
	data, err := a.obj.GetBytes(ctx, resultName(jobID))
	if errors.Is(err, jetstream.ErrObjectNotFound) {
		return nil, ErrNotFound
	}

	return data, err
}

// Ref is the reference of a stored report.
func (a *Store) Ref(jobID string, data []byte) *models.ObjectRef {
	h := sha256.Sum256(data)
	return &models.ObjectRef{Bucket: a.bucket, Name: resultName(jobID), Size: int64(len(data)), SHA256: hex.EncodeToString(h[:])}
}

// Forget removes the stored provider results of a job after a final
// publish; the report stays for republishing until it expires.
func (a *Store) Forget(ctx context.Context, jobID string, providers []string) {
	for _, p := range providers {
		a.obj.Delete(ctx, providerName(jobID, p))
	}
}

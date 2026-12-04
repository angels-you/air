"""Pure logic of the service, independent of the model: windows, pooling, ranking."""

import numpy as np

RATE = 48000
WINDOW_SECONDS = 10.0  # what the non-fusion CLAP audio encoder sees
WINDOW = int(WINDOW_SECONDS * RATE)

SCORE_TYPE = 'cosine_similarity'


def windows(samples: int, segment: float, overlap: float, limit: int) -> list[tuple[int, int]]:
    """Cut samples into [start, end) windows of segment seconds every
    (segment - overlap) seconds over the whole track; the last window is
    moved back so it ends with the track. A track shorter than a window is
    one short window. With more than limit windows the hop grows so the
    track is still covered end to end."""
    if samples <= 0:
        raise ValueError('no samples')
    if not 1.0 <= segment <= WINDOW_SECONDS:
        raise ValueError('segment_seconds must be within 1..10')
    if not 0.0 <= overlap < segment:
        raise ValueError('segment_overlap must be within 0..segment_seconds')
    if limit <= 0:
        raise ValueError('limit must be positive')

    size = int(round(segment * RATE))
    hop = int(round((segment - overlap) * RATE))

    if samples <= size:
        return [(0, samples)]

    out = [(s, s + size) for s in range(0, samples - size + 1, hop)]

    # the end of the track is covered by one more full window
    if out[-1][1] < samples:
        out.append((samples - size, samples))

    if len(out) > limit:
        last = samples - size
        out = [(s, s + size) for s in (int(round(last * i / (limit - 1))) for i in range(limit))] if limit > 1 else [(last // 2, last // 2 + size)]

    return out


def unit(matrix: np.ndarray) -> np.ndarray:
    """L2 normalize the rows; rows that are not finite or are zero become NaN."""
    m = np.asarray(matrix, dtype=np.float64)
    norm = np.linalg.norm(m, axis=-1, keepdims=True)
    bad = ~np.isfinite(norm) | (norm < 1e-12) | ~np.isfinite(m).all(axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = m / norm
    return np.where(bad, np.nan, out)


def pool(vectors: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Mean pooling: the L2 normalized mean of the L2 normalized rows.
    Returns the track vector and the indexes of the rows that were used."""
    u = unit(vectors)
    keep = [i for i in range(len(u)) if np.isfinite(u[i]).all()]
    if not keep:
        raise ValueError('no valid segment embedding')

    mean = unit(u[keep].mean(axis=0, keepdims=True))[0]
    if not np.isfinite(mean).all():
        raise ValueError('no valid track embedding')

    return mean, keep


def rank(labels: list[str], text: np.ndarray, track: np.ndarray, segments: np.ndarray, top: int) -> list[dict]:
    """Rank the labels of one dictionary for a track.

    score is the cosine similarity of the label text and the pooled audio
    vector: a relative rank inside the dictionary, not a probability.
    support is the share of the windows where the label is among the top
    labels of the dictionary: how much of the track agrees."""
    scores = text @ track
    k = min(top, len(labels))
    order = np.argsort(-scores, kind='stable')[:k]

    per = segments @ text.T  # windows x labels
    best = np.argsort(-per, axis=1, kind='stable')[:, :min(3, len(labels))]
    hits = np.zeros(len(labels))
    for row in best:
        hits[row] += 1

    return [{'label': labels[i], 'score': round(float(scores[i]), 4), 'support': round(float(hits[i] / len(segments)), 3)} for i in order]


def cohesion(track: np.ndarray, segments: np.ndarray) -> dict:
    """How alike the windows are: cosine of every window to the track vector."""
    sims = segments @ track
    return {'mean': round(float(sims.mean()), 4), 'min': round(float(sims.min()), 4)}

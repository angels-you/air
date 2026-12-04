"""Tests of the pure logic: no model needed. Run: pytest tests/test_core.py"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core  # noqa: E402

R = core.RATE


def test_short_track_is_one_window():
    assert core.windows(3 * R, 10, 2, 256) == [(0, 3 * R)]


def test_windows_cover_the_track():
    w = core.windows(60 * R, 10, 2, 256)
    assert w[0] == (0, 10 * R) and w[1] == (8 * R, 18 * R)
    assert w[-2:] == [(48 * R, 58 * R), (50 * R, 60 * R)]
    assert all(e - s == 10 * R for s, e in w)
    # every sample is inside a window
    assert all(w[i + 1][0] <= w[i][1] for i in range(len(w) - 1))


def test_exact_fit_has_no_extra_window():
    assert core.windows(26 * R, 10, 2, 256) == [(0, 10 * R), (8 * R, 18 * R), (16 * R, 26 * R)]
    assert core.windows(10 * R, 10, 2, 256) == [(0, 10 * R)]


def test_last_window_ends_with_the_track():
    assert core.windows(21 * R, 10, 0, 256) == [(0, 10 * R), (10 * R, 20 * R), (11 * R, 21 * R)]


def test_limit_spreads_the_windows():
    w = core.windows(600 * R, 10, 2, 8)
    assert len(w) == 8 and w[0][0] == 0 and w[-1][1] == 600 * R
    assert all(e - s == 10 * R for s, e in w)
    assert core.windows(600 * R, 10, 2, 1) == [(295 * R, 305 * R)]


@pytest.mark.parametrize('args', [(0, 10, 2, 8), (R, 11, 2, 8), (R, 0.5, 0, 8), (R, 10, 10, 8), (R, 10, -1, 8), (R, 10, 2, 0)])
def test_invalid(args):
    with pytest.raises(ValueError):
        core.windows(*args)


def test_pool_is_the_unit_mean_of_unit_rows():
    v = np.array([[2.0, 0.0], [0.0, 5.0], [np.nan, 1.0], [0.0, 0.0]])
    track, keep = core.pool(v)
    assert keep == [0, 1]
    assert np.allclose(track, [2 ** -0.5, 2 ** -0.5])
    with pytest.raises(ValueError):
        core.pool(np.zeros((2, 3)))


def test_rank_scores_are_cosines_and_support_counts_windows():
    text = core.unit(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]))
    segments = core.unit(np.array([[1.0, 0.1], [1.0, 0.2], [0.1, 1.0]]))
    track, _ = core.pool(segments)
    tags = core.rank(['a', 'b', 'ab', 'not_a'], text, track, segments, 3)
    assert [t['label'] for t in tags] == ['ab', 'a', 'b']
    assert tags[0]['score'] == pytest.approx(float(text[2] @ track), abs=1e-4)
    assert all(-1 <= t['score'] <= 1 for t in tags)
    # top 3 of 4 labels per window: "not_a" is never in, the others always
    assert [t['support'] for t in tags] == [1.0, 1.0, 1.0]


def test_cohesion():
    segments = core.unit(np.array([[1.0, 0.0], [1.0, 0.0]]))
    track, _ = core.pool(segments)
    assert core.cohesion(track, segments) == {'mean': 1.0, 'min': 1.0}

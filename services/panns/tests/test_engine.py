import unittest

import numpy as np

from app.engine import RATE, ranked, windows


class EngineTests(unittest.TestCase):
    def test_windows(self):
        chunks = list(windows(np.zeros(11 * RATE + 100, dtype=np.float32), 10))
        self.assertEqual([(s, n, len(c)) for s, n, c in chunks],
                         [(0, 10 * RATE, 10 * RATE), (10 * RATE, RATE + 100, RATE + 100)])
        # a tail shorter than one second is padded to one second
        self.assertEqual(len(list(windows(np.zeros(100), 10))[0][2]), RATE)

    def test_rank(self):
        result = ranked(np.array([0.2, 0.9, 0.1]), np.array([0.5, 0.95, 0.3]),
                        [("a", "A"), ("b", "B"), ("c", "C")], 2)
        self.assertEqual([r["id"] for r in result], ["b", "a"])
        self.assertEqual(result[0], {"index": 1, "id": "b", "label": "B", "score": 0.9, "max": 0.95})


if __name__ == "__main__":
    unittest.main()

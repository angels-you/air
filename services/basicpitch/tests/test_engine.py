import unittest

import numpy as np

from app.engine import KEY_METHOD, estimate_key, note_name, stats


def note(start, end, pitch, amp=0.5, bends=None):
    return (start, end, pitch, amp, bends)


class StatsTests(unittest.TestCase):
    def test_empty(self):
        s = stats([], 10.0)
        self.assertEqual(s["note_count"], 0)
        self.assertEqual(s["notes_per_second"], 0)
        for key in ("pitch_min_midi", "pitch_class_histogram", "polyphony_mean", "key_estimate", "pitch_bend_share"):
            self.assertIsNone(s[key])

    def test_names(self):
        self.assertEqual([note_name(m) for m in (21, 60, 69, 108)], ["A0", "C4", "A4", "C8"])

    def test_basic(self):
        # C4 for 2 s, E4 for 1 s sounding together with the second half of C4, G5 alone for 1 s
        notes = [note(0, 2, 60), note(1, 2, 64, bends=[0, 1, 4]), note(3, 4, 79, bends=[1, 1, 1])]
        s = stats(notes, 8.0)
        self.assertEqual((s["pitch_min_midi"], s["pitch_max_midi"]), (60, 79))
        self.assertEqual((s["pitch_min_note"], s["pitch_max_note"]), ("C4", "G5"))
        self.assertEqual(s["pitch_range_semitones"], 19)
        self.assertEqual(s["notes_per_second"], 0.375)
        self.assertEqual(s["pitch_median_midi"], 64)
        hist = s["pitch_class_histogram"]
        self.assertEqual(len(hist), 12)
        self.assertAlmostEqual(sum(hist), 1.0, places=3)
        self.assertEqual((hist[0], hist[4], hist[7]), (0.5, 0.25, 0.25))
        self.assertEqual(s["pitch_class_top"][0], "C")
        # 4 note seconds over 3 sounding seconds
        self.assertEqual(s["polyphony_mean"], 1.333)
        self.assertEqual(s["polyphony_max"], 2)
        self.assertEqual(s["note_coverage"], 0.375)
        self.assertEqual(s["register_share"], {"low": 0.0, "mid": 0.75, "high": 0.25})
        # one of the two notes with bends moves a semitone or more; a constant offset is no bend
        self.assertEqual(s["pitch_bend_share"], 0.5)
        self.assertIsNone(s["key_estimate"])  # too few notes

    def test_touching_notes_are_not_polyphony(self):
        s = stats([note(0, 1, 60), note(1, 2, 62)], 2.0)
        self.assertEqual((s["polyphony_mean"], s["polyphony_max"], s["note_coverage"]), (1.0, 1, 1.0))

    def test_key(self):
        hist = np.zeros(12)
        hist[[9, 11, 0, 2, 4, 5, 7]] = [3, 1, 2, 1, 2, 1, 1]  # A natural minor, weight on A C E
        k = estimate_key(hist / hist.sum())
        self.assertEqual((k["key"], k["scale"], k["method"]), ("A", "minor", KEY_METHOD))
        self.assertIsNone(estimate_key(np.full(12, 1 / 12)))  # flat histogram: no key

    def test_key_needs_notes(self):
        notes = [note(i, i + 0.5, p) for i, p in enumerate([60, 62, 64, 65, 67, 69, 71, 72] * 4)]
        k = stats(notes, 40.0)["key_estimate"]
        self.assertEqual((k["key"], k["scale"]), ("C", "major"))


if __name__ == "__main__":
    unittest.main()

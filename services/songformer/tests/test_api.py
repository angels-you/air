"""API tests with a fake model: real ffmpeg decoding, no weights needed.

Run from services/songformer: python -m pytest tests -q
"""

import io
import os
import tempfile
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app import engine, main, weights


def audio(seconds=12, rate=8000):
    """A silent mono wav."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * rate * seconds)
    return buf.getvalue()


class FakeEngine:
    """Answers two sections for any audio and remembers what it got."""

    device, threads, window, revision = "cpu", 2, 60, "139b2aa3b14bd1c6d961d0994e9fc975f1ef7fd5"
    labels = ["intro", "verse", "chorus", "bridge", "instrumental", "outro", "silence", "pre"]

    def __init__(self):
        self.seen = None

    def analyze(self, wave_):
        self.seen = wave_
        duration = round(len(wave_) / engine.RATE, 3)
        half = round(duration / 2, 3)
        return {"duration": duration, "segments": [
            {"start": 0.0, "end": half, "label": "intro", "confidence": 0.91},
            {"start": half, "end": duration, "label": "chorus", "confidence": 0.77},
        ]}


class APITest(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.patches = [
            patch.object(main, "load", lambda: None),  # no weights in the tests
            patch.object(main, "API_KEY", "test"),
            patch.object(main.state, "engine", self.engine),
            patch.object(main.state, "error", ""),
        ]
        for p in self.patches:
            p.start()
        self.c = TestClient(main.app)
        self.h = {"Content-Type": "application/octet-stream", "Authorization": "Bearer test"}

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def code(self, r):
        return r.json()["error"]["code"]

    def test_health(self):
        r = self.c.get("/healthz")
        self.assertEqual((r.status_code, r.json()), (200, {"status": "ok", "provider": "songformer"}))

        r = self.c.get("/readyz")
        self.assertEqual((r.status_code, r.json()["status"], r.json()["device"], r.json()["window_seconds"]), (200, "ready", "cpu", 60))
        self.assertIn("pre", r.json()["labels"])

        with patch.object(main.state, "engine", None):
            r = self.c.get("/readyz")
            self.assertEqual((r.status_code, r.json()["status"]), (503, "loading"))
            with patch.object(main.state, "error", "OSError: no weights"):
                r = self.c.get("/readyz")
                self.assertEqual((r.status_code, r.json()["status"], r.json()["error"]), (503, "failed", "OSError: no weights"))

    def test_structure(self):
        r = self.c.post("/v1/structure", content=audio(12), headers=self.h)
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()

        # the common interface of AIR
        self.assertEqual(body["provider"], "songformer")
        self.assertEqual(body["duration"], 12.0)
        self.assertEqual([(s["start"], s["end"], s["label"]) for s in body["segments"]], [(0.0, 6.0, "intro"), (6.0, 12.0, "chorus")])

        # what the service adds
        self.assertEqual((body["model"], body["device"], body["window_seconds"]), ("SongFormer", "cpu", 60))
        self.assertEqual(body["confidence_type"], "mean_softmax_probability")
        self.assertIn("code 139b2aa3b14b", body["version"])
        self.assertIn("weights " + weights.REPOS["songformer"]["revision"][:12], body["version"])
        self.assertGreaterEqual(body["processing_ms"], 0)

        # the model got 24 kHz mono float32
        self.assertEqual((self.engine.seen.dtype, len(self.engine.seen)), (np.dtype("<f4"), 12 * engine.RATE))
        self.assertFalse(main.state.lock.locked())

    def test_rejects(self):
        r = self.c.post("/v1/structure", content=audio(), headers={"Content-Type": "application/octet-stream"})
        self.assertEqual((r.status_code, self.code(r)), (401, "unauthorized"))

        r = self.c.post("/v1/structure", content=b"bad", headers=self.h)
        self.assertEqual((r.status_code, self.code(r)), (422, "invalid_audio"))

        r = self.c.post("/v1/structure", content=b"", headers=self.h)
        self.assertEqual((r.status_code, self.code(r)), (400, "bad_request"))

        r = self.c.post("/v1/structure", content=audio(3), headers=self.h)
        self.assertEqual((r.status_code, self.code(r)), (422, "too_short"))

        r = self.c.post("/v1/structure", files={"file": ("a.wav", audio())}, headers={"Authorization": "Bearer test"})
        self.assertEqual((r.status_code, self.code(r)), (415, "bad_request"))

        with patch.object(main, "MAX_BYTES", 1000):
            r = self.c.post("/v1/structure", content=audio(), headers=self.h)
            self.assertEqual((r.status_code, self.code(r)), (413, "too_large"))

        with patch.object(main, "MAX_SECONDS", 11.0):
            r = self.c.post("/v1/structure", content=audio(12), headers=self.h)
            self.assertEqual((r.status_code, self.code(r)), (413, "too_long"))

        r = self.c.get("/v1/nothing")
        self.assertEqual((r.status_code, self.code(r)), (404, "http"))

        self.assertFalse(main.state.lock.locked())

    def test_not_ready(self):
        with patch.object(main.state, "engine", None):
            r = self.c.post("/v1/structure", content=audio(), headers=self.h)
            self.assertEqual((r.status_code, self.code(r)), (503, "not_ready"))
            with patch.object(main.state, "error", "OSError: no weights"):
                r = self.c.post("/v1/structure", content=audio(), headers=self.h)
                self.assertEqual((r.status_code, self.code(r)), (503, "model_unavailable"))

    def test_busy(self):
        main.state.lock.acquire()
        try:
            r = self.c.post("/v1/structure", content=audio(), headers=self.h)
            self.assertEqual((r.status_code, self.code(r), r.headers["retry-after"]), (429, "busy", "10"))
        finally:
            main.state.lock.release()

    def test_failure_is_not_leaked(self):
        def fail(_):
            raise RuntimeError("secret /tmp/path")

        with patch.object(self.engine, "analyze", fail):
            r = self.c.post("/v1/structure", content=audio(), headers=self.h)
        self.assertEqual((r.status_code, r.json()), (500, {"error": {"code": "internal", "message": "inference failed"}}))
        self.assertFalse(main.state.lock.locked())


class EngineTest(unittest.TestCase):
    """The parts of the inference that need no model."""

    def test_spans(self):
        self.assertEqual(engine.spans(100000, 40000), [(0, 40000), (40000, 80000), (80000, 100000)])
        # a tail the encoders cannot read is dropped, not looped over
        self.assertEqual(engine.spans(81000, 40000), [(0, 40000), (40000, 80000)])
        self.assertEqual(engine.spans(0, 40000), [])

    def test_rules(self):
        # a first and a last section under a second join the neighbour
        msa = [(0.0, "silence"), (0.5, "intro"), (20.0, "verse"), (59.6, "outro"), (60.0, "end")]
        self.assertEqual(engine.rules(msa), [(0.0, "intro"), (20.0, "verse"), (60.0, "end")])

        # a short repeat of one label at the start is one section
        msa = [(0.0, "intro"), (8.0, "intro"), (20.0, "verse"), (60.0, "end")]
        self.assertEqual(engine.rules(msa), [(0.0, "intro"), (20.0, "verse"), (60.0, "end")])

        self.assertEqual(engine.rules([(0.0, "verse"), (30.0, "end")]), [(0.0, "verse"), (30.0, "end")])

    def test_sections(self):
        frames = int(60 * engine.FRAME_RATE)
        probs = np.full((frames, 8), 0.05, dtype=np.float32)
        probs[: int(20 * engine.FRAME_RATE), 0] = 0.9
        probs[int(20 * engine.FRAME_RATE):, 1] = 0.6

        msa = [(0.0, "intro"), (20.0, "verse"), (59.88, "end")]
        out = engine.sections(msa, probs, {"intro": 0, "verse": 1}, 60.0)

        self.assertEqual([(s["start"], s["end"], s["label"]) for s in out], [(0.0, 20.0, "intro"), (20.0, 60.0, "verse")])
        # the mean over the frames of the segment; the frame on the boundary is shared
        self.assertAlmostEqual(out[0]["confidence"], 0.9, delta=0.02)
        self.assertAlmostEqual(out[1]["confidence"], 0.6, delta=0.02)

        # a label the model does not score has no confidence
        out = engine.sections([(0.0, "solo"), (60.0, "end")], probs, {"intro": 0}, 60.0)
        self.assertEqual(out, [{"start": 0.0, "end": 60.0, "label": "solo"}])

        # the names of the model become the section types of AIR
        out = engine.sections([(0.0, "inst"), (20.0, "pre-chorus"), (60.0, "end")], probs, {"inst": 0, "pre-chorus": 1}, 60.0)
        self.assertEqual([s["label"] for s in out], ["instrumental", "pre"])
        self.assertAlmostEqual(out[0]["confidence"], 0.9, delta=0.02)


    def test_one_piece_window_is_encoded_once(self):
        import torch

        calls = []

        class Head:
            def infer(self, input_embeddings, **kwargs):
                frames = input_embeddings.shape[1]
                self.width = input_embeddings.shape[2]
                return None, {"function_logits": torch.zeros(1, frames, 8), "boundary_logits": torch.zeros(1, frames)}

        eng = object.__new__(engine.Engine)
        eng.device, eng.dataset, eng.mask, eng.model = "cpu", 0, None, Head()

        def encode(audio):
            calls.append(audio.shape[0])
            frames = audio.shape[0] * 25 // engine.RATE
            return torch.ones(1, frames, 4), torch.ones(1, frames, 4)

        eng.encode = encode

        # 30 s: the whole window is its only piece
        f, b = eng.logits(torch.zeros(30 * engine.RATE))
        self.assertEqual(calls, [30 * engine.RATE])
        self.assertEqual((tuple(f.shape), tuple(b.shape), eng.model.width), ((750, 8), (750,), 16))

        # 60 s: the whole window and two pieces
        calls.clear()
        eng.logits(torch.zeros(60 * engine.RATE))
        self.assertEqual(calls, [60 * engine.RATE, 30 * engine.RATE, 30 * engine.RATE])

        # a short last window is one piece too
        calls.clear()
        eng.logits(torch.zeros(12 * engine.RATE))
        self.assertEqual(calls, [12 * engine.RATE])


class WeightsTest(unittest.TestCase):
    def test_pinned(self):
        for name, repo in weights.REPOS.items():
            self.assertRegex(repo["revision"], r"^[0-9a-f]{40}$", name)
            self.assertTrue(repo["files"], name)
            self.assertTrue(repo["sha256"], name)
            for file, digest in repo["sha256"].items():
                self.assertIn(file, repo["files"], name)
                self.assertRegex(digest, r"^[0-9a-f]{64}$", name)

    def test_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(len(weights.missing(root)), sum(len(r["files"]) for r in weights.REPOS.values()))

            for name, repo in weights.REPOS.items():
                os.makedirs(weights.path(root, name))
                for file in repo["files"]:
                    with open(weights.path(root, name, file), "wb") as out:
                        out.write(b"x")

            self.assertEqual(weights.missing(root), [])
            # every file with a pinned hash is not the pinned one
            self.assertEqual(len(weights.corrupt(root)), sum(len(r["sha256"]) for r in weights.REPOS.values()))


if __name__ == "__main__":
    unittest.main()

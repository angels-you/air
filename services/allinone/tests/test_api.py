"""API tests with a fake model: real ffmpeg decoding, no weights needed.

Run from services/allinone: ALLINONE_PRELOAD=false python -m pytest tests -q
"""

import io
import os
import tempfile
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import patch

os.environ["ALLINONE_PRELOAD"] = "false"

import numpy as np
from fastapi.testclient import TestClient

from app import main


def audio(seconds=6):
    """A silent mono wav."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 8000 * seconds)
    return buf.getvalue()


def fake_result():
    """What the model returns for 6 seconds: 100 fps activations, 10 labels."""
    label = np.full((10, 600), 0.02, dtype=np.float32)
    label[2, :300] = 0.82  # intro
    label[9, 300:] = 0.64  # chorus
    segment = np.zeros(600, dtype=np.float32)
    segment[300] = 0.9
    beat = np.zeros(600, dtype=np.float32)
    beat[[50, 100, 150, 200]] = 0.8
    return SimpleNamespace(
        bpm=120, beats=[0.5, 1.0, 1.5, 2.0], downbeats=[0.5], beat_positions=[1, 2, 3, 4],
        segments=[SimpleNamespace(start=0.0, end=3.0, label="intro"), SimpleNamespace(start=3.0, end=6.0, label="chorus")],
        activations={"label": label, "segment": segment, "beat": beat, "downbeat": beat},
        activation_fps=100.0,
    )


class APITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [patch.object(main, "WORK", self.tmp.name), patch.object(main, "API_KEY", "test")]
        for p in self.patches:
            p.start()
        self.c = TestClient(main.app)
        self.h = {"Content-Type": "application/octet-stream", "Authorization": "Bearer test"}

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def code(self, r):
        return r.json()["error"]["code"]

    def test_health(self):
        self.assertEqual(self.c.get("/healthz").status_code, 200)
        r = self.c.get("/readyz")
        self.assertEqual(r.status_code, 503)
        self.assertFalse(r.json()["model_loaded"])
        with patch.object(main.state, "session", object()):
            r = self.c.get("/readyz")
            self.assertEqual((r.status_code, r.json()["status"]), (200, "ready"))

    def test_rejects(self):
        r = self.c.post("/v1/analyze", content=audio(), headers={"Content-Type": "application/octet-stream"})
        self.assertEqual((r.status_code, self.code(r)), (401, "unauthorized"))
        r = self.c.post("/v1/analyze", content=b"bad", headers=self.h)
        self.assertEqual((r.status_code, self.code(r)), (422, "invalid_audio"))
        r = self.c.post("/v1/analyze", content=b"", headers=self.h)
        self.assertEqual((r.status_code, self.code(r)), (422, "invalid_audio"))
        r = self.c.post("/v1/analyze", content=audio(1), headers=self.h)
        self.assertEqual((r.status_code, self.code(r)), (422, "too_short"))
        r = self.c.post("/v1/analyze", files={"file": audio()}, headers={"Authorization": "Bearer test"})
        self.assertEqual(r.status_code, 415)
        with patch.object(main, "MAX_BYTES", 100):
            r = self.c.post("/v1/analyze", content=audio(), headers=self.h)
            self.assertEqual((r.status_code, self.code(r)), (413, "too_large"))
        with patch.object(main, "MAX_SECONDS", 5):
            r = self.c.post("/v1/analyze", content=audio(), headers=self.h)
            self.assertEqual((r.status_code, self.code(r)), (413, "too_long"))
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_model_failures(self):
        def broken():
            main.state.error = "RuntimeError: no weights"
            raise RuntimeError("no weights")

        with patch.object(main, "load", broken):
            r = self.c.post("/v1/analyze", content=audio(), headers=self.h)
            self.assertEqual((r.status_code, self.code(r)), (503, "model_unavailable"))
        main.state.error = ""

        with patch.object(main.state, "loading", True):
            r = self.c.post("/v1/analyze", content=audio(), headers=self.h)
            self.assertEqual((r.status_code, self.code(r)), (503, "not_ready"))

        def crash(*args, **kwargs):
            raise ValueError("boom")

        with patch.object(main, "load", return_value=SimpleNamespace(infer=crash)):
            r = self.c.post("/v1/analyze", content=audio(), headers=self.h)
            self.assertEqual((r.status_code, self.code(r)), (500, "inference_failed"))
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_analyze(self):
        seen = {}

        def infer(path, **kwargs):
            seen.update(kwargs, path=path)
            return fake_result()

        with patch.object(main, "load", return_value=SimpleNamespace(infer=infer)):
            r = self.c.post("/v1/analyze", content=audio(), headers=self.h)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()

        self.assertTrue(seen["include_activations"])
        self.assertFalse(seen["keep_byproducts"])
        self.assertEqual(d["bpm"], 120)
        self.assertEqual(d["duration"], 6.0)
        self.assertEqual(d["beats"], [0.5, 1.0, 1.5, 2.0])
        self.assertEqual(d["beat_positions"], [1, 2, 3, 4])
        self.assertAlmostEqual(d["beat_strength"], 0.8, places=3)
        self.assertEqual([s["label"] for s in d["segments"]], ["intro", "chorus"])
        self.assertAlmostEqual(d["segments"][0]["confidence"], 0.82, places=3)
        self.assertAlmostEqual(d["segments"][1]["confidence"], 0.64, places=3)
        self.assertNotIn("boundary", d["segments"][0])  # the track start is no boundary
        self.assertAlmostEqual(d["segments"][1]["boundary"], 0.9, places=3)
        self.assertNotIn("activations", d)
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_stems(self):
        seen = {}

        def infer(path=None, **kwargs):
            seen.update(kwargs, path=path)
            for name in main.STEMS:  # decoded to 44.1 kHz wavs in the work folder
                with wave.open(str(getattr(kwargs["stems_input"], name)), "rb") as w:
                    self.assertEqual(w.getframerate(), 44100)
            return fake_result()

        files = {name: (name + ".wav", audio(), "audio/wav") for name in main.STEMS}
        auth = {"Authorization": "Bearer test"}
        with patch.object(main, "load", return_value=SimpleNamespace(infer=infer)):
            r = self.c.post("/v1/analyze-stems", files=files, headers=auth)
            self.assertEqual(r.status_code, 200, r.text)
            d = r.json()
            self.assertIsNone(seen["path"])
            self.assertEqual((d["separator"], d["duration"], d["bpm"]), ("uploaded_stems", 6.0, 120))

            r = self.c.post("/v1/analyze-stems", files={k: v for k, v in files.items() if k != "drums"}, headers=auth)
            self.assertEqual((r.status_code, self.code(r)), (422, "invalid_audio"))

            uneven = dict(files, vocals=("vocals.wav", audio(9), "audio/wav"))
            r = self.c.post("/v1/analyze-stems", files=uneven, headers=auth)
            self.assertEqual((r.status_code, self.code(r)), (422, "invalid_audio"))

            r = self.c.post("/v1/analyze-stems", content=audio(), headers=self.h)
            self.assertEqual(r.status_code, 415)
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_no_beats(self):
        quiet = SimpleNamespace(bpm=None, beats=[], downbeats=[], beat_positions=[], activations=None, activation_fps=None,
                                segments=[SimpleNamespace(start=0.0, end=6.0, label="inst")])
        with patch.object(main, "load", return_value=SimpleNamespace(infer=lambda *a, **k: quiet)):
            d = self.c.post("/v1/analyze", content=audio(), headers=self.h).json()
        self.assertIsNone(d["bpm"])
        self.assertIsNone(d["beat_strength"])
        self.assertEqual(d["segments"], [{"start": 0.0, "end": 6.0, "label": "inst"}])


if __name__ == "__main__":
    unittest.main()

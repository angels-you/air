"""Offline checks of the four-model benchmark contract."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import bench
from compare import compare


class TestBundle(unittest.TestCase):
    def setUp(self):
        self.data = {
            "info": {"device": "cuda"},
            "clap": {"device": "cuda", "embedding": [1.0] + [0.0] * 511,
                     "tags": {k: [{"label": "sample"}] for k in bench.DICTS}},
            "demucs": {"energy_share": dict(bass=0.1, other=0.5, vocals=0, drums=0.4)},
            "allinone": {"segments": [{"start": 0, "end": 20, "label": "intro"}]},
            "whisper": {"task": "transcribe", "device": "cuda", "available": False},
            "peak_device_mib": 4096,
        }

    def test_silence(self):
        bench.validate(self.data, "cuda")

    def test_agreement(self):
        self.data.update(elapsed_ms=2000)
        self.data["allinone"].update(bpm=100)
        self.data["whisper"].update(text="", language=None)
        ref = json.loads(json.dumps(self.data))
        ref["elapsed_ms"] = 8000
        ref["allinone"]["segments"][0]["end"] = 19.91
        ref["demucs"]["energy_share"]["vocals"] = 0.002
        stats = compare(self.data, ref)
        self.assertEqual(stats["speedup"], 4)
        self.assertEqual(stats["max_boundary_delta_s"], 0.09)
        self.assertEqual(stats["max_energy_share_delta"], 0.002)
        self.assertIsNone(stats["word_sequence_similarity"])
        ref["allinone"]["segments"][0]["label"] = "verse"
        self.assertIsNone(compare(self.data, ref)["max_boundary_delta_s"])

    def test_incomplete(self):
        self.data["clap"]["embedding"].pop()
        with self.assertRaises(ValueError):
            bench.validate(self.data, "cuda")
        self.setUp()
        self.data["whisper"]["device"] = "cpu"
        with self.assertRaises(ValueError):
            bench.validate(self.data, "cuda")

    def test_no_replay(self):
        config = json.loads(Path(__file__).with_name("endpoint.json").read_text())
        self.assertEqual(config["workers"]["min"], 0)
        self.assertEqual(config["workers"]["max"], 1)
        self.assertNotEqual(config["name"], "air-clap-mvp")
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "OUT", Path(tmp)), \
                patch.object(bench, "key", return_value="test"), patch.object(bench.requests, "Session") as factory:
            session = factory.return_value
            session.get.side_effect = [Mock(status_code=200, json=Mock(return_value=config)),
                                       Mock(status_code=200, json=Mock(return_value=dict(
                                           bundle="air-four-v2", device="cuda", accelerator="gpu")))]
            session.post.return_value = Mock(status_code=502)
            audio = Path(tmp) / "private.mp3"
            audio.write_bytes(b"fixture")
            with self.assertRaises(RuntimeError):
                bench.run("test", [audio])
            session.post.assert_called_once()
            self.assertFalse(session.post.call_args.kwargs["allow_redirects"])
            self.assertEqual(session.post.call_args.kwargs["files"]["audio"][0], "audio.mp3")

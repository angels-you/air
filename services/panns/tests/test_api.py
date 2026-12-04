import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app import main
from app.engine import AudioError


class FakeEngine:
    device = "cpu"
    version = "0123456789ab"
    packages = {"panns_inference": "0.1.1", "torch": "2.7.1"}

    def __init__(self, device="cpu", threads=1):
        self.calls = []

    def analyze(self, path, top_k, embedding, segments, segment_top_k, max_seconds, window_seconds, timeout):
        with open(path, "rb") as f:
            body = f.read()
        self.calls.append((body, top_k, embedding, segments, segment_top_k))
        if body == b"bad":
            raise AudioError("Audio cannot be decoded or decode timed out")
        return {"model": main.MODEL, "tags": []}


class ApiTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(main, "Engine", FakeEngine)
        patch.start()
        self.addCleanup(patch.stop)
        self.client = TestClient(main.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.headers = {"content-type": "application/octet-stream"}

    def test_ready_and_model(self):
        r = self.client.get("/readyz")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ready", "model": main.MODEL, "version": "0123456789ab"})
        m = self.client.get("/v1/model").json()
        self.assertEqual((m["classes"], m["embedding_dim"], m["sample_rate"]), (527, 2048, 32000))

    def test_analyze(self):
        r = self.client.post("/v1/analyze?top_k=7&segments=true&segment_top_k=3", content=b"RIFF", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(main.app.state.engine.calls, [(b"RIFF", 7, True, True, 3)])

    def test_errors(self):
        post = self.client.post
        self.assertEqual(post("/v1/analyze", content=b"x", headers={"content-type": "text/plain"}).status_code, 415)
        self.assertEqual(post("/v1/analyze", content=b"", headers=self.headers).status_code, 400)
        self.assertEqual(post("/v1/analyze?top_k=0", content=b"x", headers=self.headers).status_code, 422)
        r = post("/v1/analyze", content=b"bad", headers=self.headers)
        self.assertEqual((r.status_code, r.json()["detail"]), (422, "Audio cannot be decoded or decode timed out"))
        with mock.patch.object(main, "MAX_BYTES", 2):
            self.assertEqual(post("/v1/analyze", content=b"xxx", headers=self.headers).status_code, 413)

    def test_api_key(self):
        with mock.patch.object(main, "API_KEY", "secret"):
            self.assertEqual(self.client.post("/v1/analyze", content=b"x", headers=self.headers).status_code, 401)
            ok = dict(self.headers, authorization="Bearer secret")
            self.assertEqual(self.client.post("/v1/analyze", content=b"x", headers=ok).status_code, 200)


if __name__ == "__main__":
    unittest.main()

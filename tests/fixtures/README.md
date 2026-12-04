# Test fixtures

No artist music is stored here. Tests generate audio with ffmpeg (`-f lavfi -i sine=...`, `anoisesrc`) into `t.TempDir()`, and the Python tests synthesize click tracks with numpy. External APIs are mocked with `httptest` servers, and NATS tests start a local `nats-server -js`.

Add a recorded fixture only if you hold the rights to it, and name its source and licence next to it.

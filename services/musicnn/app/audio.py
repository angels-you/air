"""Decode untrusted uploads locally, with resource and duration bounds."""
import subprocess

import numpy as np

SR = 16000


class AudioError(ValueError):
    """The upload is not usable audio; code is the error code of the API."""

    def __init__(self, message, code="invalid_audio"):
        super().__init__(message)
        self.code = code


def decode(path, max_seconds, min_samples=1):
    """Mono 16 kHz float32 samples of the first audio stream of path."""
    # local file and pipe protocols only: an uploaded playlist must not fetch urls.
    # one second over the limit is decoded to detect a too long file.
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-i", str(path), "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-t", str(max_seconds + 1), "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        raise AudioError("audio decoding timed out") from exc
    if result.returncode or not result.stdout:
        raise AudioError("cannot decode audio")
    audio = np.frombuffer(result.stdout[: len(result.stdout) // 4 * 4], dtype="<f4").copy()
    if len(audio) > max_seconds * SR:
        raise AudioError("audio duration exceeds the limit")
    if not np.isfinite(audio).all():
        raise AudioError("invalid audio samples")
    if len(audio) < min_samples:
        raise AudioError(f"audio shorter than {min_samples / SR:.2f} seconds", "too_short")
    return audio

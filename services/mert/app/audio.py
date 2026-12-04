import subprocess

import numpy as np

RATE = 24000

# the conv front end needs some signal: a shorter tail joins the previous window
MIN_TAIL = RATE


class TooShort(ValueError):
    """The audio is shorter than one usable window."""


def decode(path: str, max_seconds: int, timeout: int) -> np.ndarray:
    """Mono 24 kHz float32 PCM of the first audio stream; bounded by max_seconds."""
    # one second beyond the limit detects oversize audio without reading it all
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
           '-protocol_whitelist', 'file,pipe', '-format_whitelist',
           'mp3,wav,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2,aac,matroska,webm,aiff,ape,asf,ac3',
           '-threads', '1', '-i', path, '-map', '0:a:0', '-vn', '-sn', '-dn',
           '-t', str(max_seconds + 1), '-ac', '1', '-ar', str(RATE),
           '-f', 'f32le', 'pipe:1']
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                check=True, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError('Audio decode failed or timed out') from exc
    except FileNotFoundError as exc:
        raise RuntimeError('ffmpeg is not installed') from exc

    samples = np.frombuffer(result.stdout[:len(result.stdout) // 4 * 4], dtype='<f4').copy()
    if len(samples) > RATE * max_seconds:
        raise ValueError('Audio exceeds maximum duration')
    if len(samples) < RATE:
        raise TooShort('Audio must be at least 1 second')
    if not np.isfinite(samples).all():
        raise ValueError('Non-finite audio samples')

    return samples


def windows(size: int, chunk: int):
    """Consecutive windows of chunk samples; a tail under MIN_TAIL joins the last one."""
    start = 0
    while start < size:
        end = min(start + chunk, size)
        if 0 < size - end < MIN_TAIL:
            end = size
        yield start, end
        start = end


def groups(count: int, per: int, limit: int):
    """Ranges of consecutive windows, per windows each, at most limit ranges."""
    per = max(1, per)
    if limit > 0 and count > per * limit:
        per = -(-count // limit)

    return [(i, min(i + per, count)) for i in range(0, count, per)]

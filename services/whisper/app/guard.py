"""Hallucination guards and confidence of a lyrics transcription.

Whisper is trained on subtitles. On music without clear words it tends to
print what subtitles say there: cue lines ("[Music]", "ПОЗИТИВНАЯ МУЗЫКА"),
subtitle credits ("Редактор субтитров ...", "Thanks for watching"), or it
loops one line. The guards drop such segments; nothing is ever added or
rewritten. Pure python: no model needed, see tests/test_guard.py.

no_speech_prob is not used by the guards. Measured on sung music: with
`small` it is 0.3..0.97 on clearly sung lines and 0.57..0.8 on invented
ones, with `large-v3-turbo` it is 0.00 everywhere. Whisper's own rule
(no_speech_prob > 0.6 and avg_logprob < -1) still runs inside the decoder.
"""

import math
import os
import re
import unicodedata
import zlib
from dataclasses import dataclass


def _env(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Limits:
    """Thresholds of the guards (WHISPER_GUARD_* keys)."""

    logprob_min: float = -1.0  # avg_logprob of the window under this: dropped
    compression_max: float = 3.0  # gzip ratio over this: a loop
    word_prob_min: float = 0.3  # mean word probability of the line under this: dropped
    repeat_max: int = 8  # the same line more than this many times in a row: the rest dropped
    letters_per_second: float = 35.0  # a line faster than this cannot have been sung
    sparse_words: int = 12  # fewer words than this in the whole track ...
    sparse_share: float = 0.05  # ... covering less than this share of it: no lyrics at all
    isolated_gap: float = 5.0  # seconds without another line on both sides: the line is alone
    isolated_words: int = 6  # a lone line of at most this many words ...
    isolated_prob: float = 0.6  # ... and a mean word probability under this: dropped

    @staticmethod
    def from_env() -> "Limits":
        d = Limits()
        return Limits(
            logprob_min=_env("WHISPER_GUARD_LOGPROB", d.logprob_min),
            compression_max=_env("WHISPER_GUARD_COMPRESSION", d.compression_max),
            word_prob_min=_env("WHISPER_GUARD_WORD_PROB", d.word_prob_min),
            repeat_max=int(_env("WHISPER_GUARD_REPEAT", d.repeat_max)),
            letters_per_second=_env("WHISPER_GUARD_LETTERS_PER_SECOND", d.letters_per_second),
            sparse_words=int(_env("WHISPER_GUARD_SPARSE_WORDS", d.sparse_words)),
            sparse_share=_env("WHISPER_GUARD_SPARSE_SHARE", d.sparse_share),
            isolated_gap=_env("WHISPER_GUARD_ISOLATED_GAP", d.isolated_gap),
            isolated_words=int(_env("WHISPER_GUARD_ISOLATED_WORDS", d.isolated_words)),
            isolated_prob=_env("WHISPER_GUARD_ISOLATED_PROB", d.isolated_prob),
        )


# Subtitle credits and channel phrases whisper prints over music. Matched
# against the whole normalized line (search), all lowercase.
BOILERPLATE = [
    r"субтитр",  # Субтитры сделал DimaTorzok, Редактор субтитров ..., Субтитры подогнал ...
    r"^корректор\b",
    r"^продолжение следует",
    r"^спасибо за (просмотр|внимание)",
    r"подписывайтесь на (наш )?канал",
    r"\bsubtitles? (by|made|provided|created)\b",
    r"\b(subtitled|captioned|transcribed|translated) by\b",
    r"\b(transcription|translation|captions?) by\b",
    r"\bcastingwords\b",
    r"^с вами (был|была|были)\b",
    r"\bamara\.org\b",
    r"^(thanks|thank you)( so much)? for watching",
    r"^(please |don't forget to )?(like and )?subscribe\b.*\bchannel\b",
    r"^see you (in the )?next (video|time)",
    r"\bopensubtitles\b",
    r"^untertitel\b",
    r"\bsous-titres?\b",
    r"\bsubt[ií]tulos\b",
    r"\blegendas? (pela|por)\b",
    r"\bwww\.[a-z0-9-]+\.[a-z]{2,}",
]
_BOILERPLATE = [re.compile(p) for p in BOILERPLATE]

# Cue words of sound descriptions; a line made only of these (and plain
# adjectives in an ALL CAPS or bracketed line) is not lyrics.
CUES = {
    "music", "applause", "laughter", "laughs", "instrumental", "silence", "cheering", "singing", "humming",
    "музыка", "аплодисменты", "смех", "заставка", "тишина", "песня",
    "musik", "musique", "música", "musica", "applaus",
}
CUE_LINES = re.compile(
    r"^(music|music playing|upbeat music|soft music|dramatic music|gentle music|instrumental|instrumental music|"
    r"applause|laughter|silence|музыка|играет музыка|музыкальная заставка|аплодисменты|смех|"
    r"(спокойная|позитивная|динамичная|веселая|весёлая|грустная|торжественная|лирическая|тревожная|"
    r"напряженная|напряжённая|интригующая|таинственная) музыка|musik|musique)$"
)
# What whisper says over music without words; dropped only when the line stands alone.
LONE_PHRASES = re.compile(
    r"^(thank you|thanks|thank you very much|bye|bye bye|goodbye|see you|(i.?ll |we.?ll )?see you next time|"
    r"see you later|let.?s go|okay|ok|you|oh|so|and|the end|"
    r"спасибо|пока|до свидания|до встречи|всем пока|до новых встреч|ну|и|а)$"
)
_SQUARE = re.compile(r"^(\[.*\]|\*.*\*|<.*>|\{.*\})$")
_ROUND = re.compile(r"^\(.*\)$")
_NOTES = re.compile(r"[♪♫♩♬]")
_NOT_WORD = re.compile(r"[^\w\s']", re.UNICODE)


def clean(text: str) -> str:
    """The line without the music notes whisper wraps sung text in."""

    return " ".join(_NOTES.sub(" ", text or "").split())


def normalize(text: str) -> str:
    """Lowercase text without punctuation, for comparing lines."""

    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _NOT_WORD.sub(" ", text).replace("_", " ")
    return " ".join(text.split())


def compression_ratio(text: str) -> float:
    """The gzip ratio whisper uses; high for looping text."""

    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    return len(raw) / len(zlib.compress(raw))


def is_annotation(text: str) -> bool:
    """A sound description (cue), not sung words."""

    stripped = clean(text)
    norm = normalize(stripped)
    if not norm:
        return True  # only symbols: ♪, ..., ***
    if CUE_LINES.match(norm):
        return True
    if _SQUARE.match(stripped):
        return True  # [Music], *sighs*

    words = norm.split()
    has_cue = any(w in CUES for w in words)
    if has_cue and _ROUND.match(stripped):
        return True  # (upbeat music); sung (oh yeah) is kept

    cased = [c for c in stripped if c.isalpha() and c.upper() != c.lower()]
    if has_cue and len(words) <= 3 and len(cased) >= 4 and all(c.isupper() for c in cased):
        return True  # ПОЗИТИВНАЯ МУЗЫКА

    return False


def is_boilerplate(text: str) -> bool:
    """Subtitle credits and channel phrases."""

    lowered = unicodedata.normalize("NFKC", text or "").lower().strip()
    return any(p.search(lowered) for p in _BOILERPLATE)


def segment_confidence(seg: dict) -> float | None:
    """0..1 for one segment: the geometric mean of the token probability
    (exp of avg_logprob) and the mean word probability, lowered when the
    text compresses like a loop. Not a calibrated probability."""

    lp = seg.get("avg_logprob")
    if lp is None or not math.isfinite(lp):
        return None

    conf = min(1.0, math.exp(lp))
    wp = seg.get("word_probability")
    if wp is not None and math.isfinite(wp):
        conf = math.sqrt(conf * max(0.0, min(1.0, wp)))

    cr = seg.get("compression_ratio")
    if cr is not None and math.isfinite(cr) and cr > 2.4:
        conf *= max(0.0, min(1.0, (3.4 - cr) / 1.0))

    return conf


def reason(seg: dict, limits: Limits) -> str | None:
    """Why a segment is not lyrics, None to keep it. Repeats are judged by apply()."""

    text = (seg.get("text") or "").strip()
    if not text:
        return "empty"
    if is_annotation(text):
        return "annotation"
    if is_boilerplate(text):
        return "boilerplate"

    lp = seg.get("avg_logprob")
    cr = seg.get("compression_ratio")
    wp = seg.get("word_probability")

    if lp is not None and lp < limits.logprob_min:
        return "low_logprob"

    # more letters per second than anyone sings or raps: a line squeezed into a blip
    span = float(seg["end"]) - float(seg["start"])
    letters = sum(1 for c in text if c.isalnum())
    if letters >= 4 and letters > limits.letters_per_second * max(span, 0.0):
        return "timing"

    own = compression_ratio(text) if len(text.encode("utf-8")) >= 80 else 0.0
    if (cr is not None and cr > limits.compression_max) or own > limits.compression_max:
        return "compression"
    if wp is not None and wp < limits.word_prob_min:
        return "low_confidence"

    return None


def isolated(seg: dict, before: dict | None, after: dict | None, limits: Limits) -> bool:
    """A short unsure line with nothing sung around it. Over instrumental
    parts whisper prints a lone "Thank you." or "Let's go." per window;
    sung lines come in groups."""

    if before is not None and seg["start"] - before["end"] <= limits.isolated_gap:
        return False
    if after is not None and after["start"] - seg["end"] <= limits.isolated_gap:
        return False
    norm = normalize(seg["text"])
    if len(norm.split()) > limits.isolated_words:
        return False
    if LONE_PHRASES.match(norm):
        return True

    wp = seg.get("word_probability")
    if wp is None:
        lp = seg.get("avg_logprob")
        wp = math.exp(lp) if lp is not None else None

    return wp is not None and wp < limits.isolated_prob


def apply(segments: list[dict], limits: Limits) -> tuple[list[dict], list[dict]]:
    """Splits segments into kept and dropped (with "reason"), both in time order."""

    passed, dropped = [], []
    last, run = None, 0
    for seg in segments:
        why = reason(seg, limits)
        if why is None:
            norm = normalize(seg["text"])
            run = run + 1 if norm == last else 1
            last = norm
            if run > limits.repeat_max:
                why = "repeat"

        if why is None:
            passed.append(seg)
        elif why != "empty":
            dropped.append({**seg, "reason": why})

    # lone lines, judged among the lines that passed
    kept = []
    for i, seg in enumerate(passed):
        before = passed[i - 1] if i > 0 else None
        after = passed[i + 1] if i + 1 < len(passed) else None
        if isolated(seg, before, after, limits):
            dropped.append({**seg, "reason": "isolated"})
        else:
            kept.append(seg)

    dropped.sort(key=lambda s: s["start"])
    return kept, dropped


def words_of(seg: dict) -> int:
    """Words of a segment."""

    return len(seg.get("words") or []) or len(seg["text"].split())


def sparse(kept: list[dict], duration: float, limits: Limits) -> bool:
    """A few words in a whole track are not lyrics: the residue of a vocals
    stem of an instrumental gives lines like "3.5 cm" that pass every
    other guard. Songs with words have far more of them."""

    if not kept or duration <= 0:
        return False

    words = sum(words_of(s) for s in kept)
    covered = sum(max(0.0, float(s["end"]) - float(s["start"])) for s in kept)
    return words < limits.sparse_words and covered < limits.sparse_share * duration


def active(samples, rate: int, floor_db: float, frame: float = 0.5, gap: float = 2.0, pad: float = 0.5):
    """Regions [(start, end)] in seconds where the signal is above floor_db
    (dBFS, RMS of half second frames), merged over short gaps and padded.
    A mix is active everywhere; a vocals stem is silent between phrases,
    and whisper invents text over silence and decodes it very slowly."""

    import numpy as np

    size = int(rate * frame)
    count = len(samples) // size
    if count == 0:
        return [(0.0, len(samples) / rate)]

    frames = np.asarray(samples[: count * size], dtype=np.float64).reshape(count, size)
    rms = np.sqrt((frames * frames).mean(axis=1))
    loud = rms > 10 ** (floor_db / 20)

    total = len(samples) / rate
    regions: list[list[float]] = []
    for i in np.flatnonzero(loud):
        start, end = max(0.0, i * frame - pad), min(total, (i + 1) * frame + pad)
        if regions and start - regions[-1][1] <= gap:
            regions[-1][1] = end
        else:
            regions.append([start, end])

    return [(round(float(s), 3), round(float(e), 3)) for s, e in regions]


def weighted(segments: list[dict], key: str) -> float | None:
    """Duration weighted mean of a segment value."""

    total, acc = 0.0, 0.0
    for seg in segments:
        v = seg.get(key)
        if v is None or not math.isfinite(v):
            continue
        dur = max(0.05, float(seg["end"]) - float(seg["start"]))
        acc += v * dur
        total += dur

    return acc / total if total > 0 else None


def summary(kept: list[dict]) -> dict:
    """Aggregates of the kept segments."""

    probs = [w["probability"] for s in kept for w in s.get("words") or []
             if w.get("probability") is not None and math.isfinite(w["probability"])]

    covered = sum(max(0.0, float(s["end"]) - float(s["start"])) for s in kept)
    words = sum(words_of(s) for s in kept)

    return {
        "confidence": weighted(kept, "confidence"),
        "avg_logprob": weighted(kept, "avg_logprob"),
        "no_speech_prob": weighted(kept, "no_speech_prob"),
        "compression_ratio": weighted(kept, "compression_ratio"),
        "word_probability": sum(probs) / len(probs) if probs else None,
        "low_confidence_words": sum(1 for p in probs if p < 0.5) / len(probs) if probs else None,
        "word_count": words,
        "vocal_seconds": covered,
    }

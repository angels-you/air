"""Hallucination guards: cases taken from real runs on music (texts of the model, not of the tracks)."""
from app import guard

L = guard.Limits()


def seg(start, end, text, lp=-0.3, nsp=0.8, cr=1.5, wp=0.9):
    return {"start": start, "end": end, "text": text, "avg_logprob": lp, "no_speech_prob": nsp,
            "compression_ratio": cr, "word_probability": wp}


def reasons(segments):
    kept, dropped = guard.apply(segments, L)
    return [s["text"] for s in kept], {s["text"]: s["reason"] for s in dropped}


def test_annotations():
    for text in ["ПОЗИТИВНАЯ МУЗЫКА", "[Music]", "(upbeat music)", "♪", "*sighs*", "MUSIC", "Музыка", "..."]:
        assert guard.is_annotation(text), text
    for text in ["Музыка нас связала", "(oh yeah)", "♪ la la la ♪", "I", "Чистая химия", "Stop the music now"]:
        assert not guard.is_annotation(text), text


def test_boilerplate():
    for text in ["Редактор субтитров Н.Закомолдина", "Субтитры сделал DimaTorzok", "Thanks for watching!",
                 "Subtitles by the Amara.org community", "Продолжение следует...",
                 "Transcription by CastingWords", "С вами был Игорь Негода."]:
        assert guard.is_boilerplate(text), text
    for text in ["Thank you for the music", "I keep watching you", "Спасибо тебе"]:
        assert not guard.is_boilerplate(text), text


def test_singing_with_high_no_speech_is_kept():
    # sung lines of a mix have no_speech_prob 0.5..0.97 with a good avg_logprob
    kept, dropped = reasons([seg(0, 4, "first line", nsp=0.97), seg(4, 8, "second line", nsp=0.88)])
    assert kept == ["first line", "second line"] and not dropped


def test_window_measures():
    kept, dropped = reasons([
        seg(0, 4, "bad window", lp=-1.2),
        seg(4, 8, "sung quietly", lp=-0.9, nsp=0.7),
        seg(8, 12, "loop loop", cr=3.5),
        seg(12, 16, "unsure words", wp=0.15),
        seg(16, 20, "fine"),
        seg(20, 24, "also fine"),
    ])
    assert kept == ["sung quietly", "fine", "also fine"]
    assert dropped == {"bad window": "low_logprob", "loop loop": "compression", "unsure words": "low_confidence"}


def test_own_compression():
    line = "la la la la la la " * 30
    assert guard.reason(seg(0, 60, line, cr=1.0), L) == "compression"


def test_repeat_run():
    lines = [seg(i * 3, i * 3 + 3, "I take your photo") for i in range(12)]
    kept, dropped = guard.apply(lines, L)
    assert len(kept) == L.repeat_max and len(dropped) == 12 - L.repeat_max
    assert all(d["reason"] == "repeat" for d in dropped)


def test_instrumental_blips():
    # what large-v3-turbo printed over an instrumental track
    kept, dropped = reasons([
        seg(2.66, 4.06, "And", lp=-2.42, nsp=0.0, wp=0.012),
        seg(38.70, 38.88, "Thank you.", lp=-0.67, nsp=0.0, wp=0.527),
        seg(90.00, 91.02, "Let's go.", lp=-0.82, nsp=0.0, wp=0.42),
        seg(149.78, 149.92, "I'll see you next time.", lp=-0.82, nsp=0.0, wp=0.579),
        seg(186.16, 188.02, "Thank you.", lp=-0.49, nsp=0.0, wp=0.95),
        seg(242.52, 245.32, "We'll see you next time.", lp=-0.76, nsp=0.0, wp=0.67),
    ])
    assert kept == []
    assert set(dropped.values()) <= {"low_logprob", "timing", "isolated"}


def test_lone_sure_line_is_kept():
    kept, _ = reasons([seg(10, 14, "Somebody sang this alone", wp=0.95)])
    assert kept == ["Somebody sang this alone"]


def test_summary_and_confidence():
    a = seg(0, 4, "one two", lp=-0.2, wp=0.9)
    a["words"] = [{"probability": 0.9}, {"probability": 0.4}]
    a["confidence"] = guard.segment_confidence(a)
    s = guard.summary([a])
    assert 0.8 < a["confidence"] < 0.9
    assert s["word_count"] == 2 and s["low_confidence_words"] == 0.5 and s["vocal_seconds"] == 4
    assert abs(s["avg_logprob"] + 0.2) < 1e-9
    assert guard.summary([])["confidence"] is None
    assert guard.segment_confidence({"avg_logprob": None}) is None
    looping = seg(0, 4, "x", lp=-0.2, wp=0.9, cr=3.4)
    assert guard.segment_confidence(looping) == 0


def test_sparse():
    # what small printed over the vocals stem of an instrumental
    lines = [seg(72.1, 75, "3.5 cm", wp=0.78), seg(79.12, 81.5, "4.5 cm", wp=0.8), seg(81.5, 85, "5.5 cm", wp=0.83)]
    kept, _ = guard.apply(lines, L)
    assert len(kept) == 3 and guard.sparse(kept, 245.8, L)
    assert not guard.sparse(kept, 30.0, L)  # a short clip with three lines
    many = [seg(i * 4, i * 4 + 3, "one two three four") for i in range(5)]
    assert not guard.sparse(many, 245.8, L) and not guard.sparse([], 245.8, L)


def test_active_regions():
    import numpy as np

    rate = 16000
    audio = np.zeros(rate * 60, dtype=np.float32)
    audio[rate * 10: rate * 14] = 0.1  # -20 dBFS
    audio[rate * 15: rate * 16] = 0.1  # joins the first over a 1 s gap
    audio[rate * 40: rate * 41] = 0.1
    audio[rate * 50: rate * 51] = 0.0005  # -66 dBFS: under the gate
    assert guard.active(audio, rate, -50) == [(9.5, 16.5), (39.5, 41.5)]
    assert guard.active(np.zeros(rate * 5, dtype=np.float32), rate, -50) == []
    assert guard.active(np.full(rate * 5, 0.1, dtype=np.float32), rate, -50) == [(0.0, 5.0)]
